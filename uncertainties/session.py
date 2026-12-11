# coding=utf-8

"""
Cross-batch persistence of correlated error sources within a measurement
session.

The :mod:`uncertainties` package tracks correlations through the identity of
the underlying :class:`~uncertainties.core.Variable` error sources: two
expressions are correlated because they share the very same ``Variable``
objects in their derivative mappings.  A single ``pickle.dumps()`` call keeps
this object identity through its memo, but two expressions that are saved in
*separate* pickle batches (for instance two files written at different
times) each get their own copy of every shared variable when restored.  The
common error source is then split into two independent variables and exact
cancellations (such as the sum of two complementary readings derived from the
same measurement) become non-zero.

:class:`MeasurementSession` adds a session-scoped identity registry on top of
the standard pickle machinery.  Variables encountered while serializing a
batch receive a stable identity ``(session id, source id)``, encoded as a
pickle *persistent id*.  When a batch is restored through the same session,
variables carrying the same identity are resolved to the same canonical
``Variable`` object: separately restored expressions therefore keep sharing
their common error sources, and all joint covariances are preserved exactly.

Different :class:`MeasurementSession` instances use independent identity
namespaces: batches belonging to one measurement session never merge with the
error sources of another session.  The identity is attached to the restored
variables as well, so expressions obtained after restoration can be computed
with and persisted again, and the correlation chain keeps being rebuilt.

Standard ``pickle`` usage without a session is completely unchanged: a single
object graph is still serialized and restored exactly as before, including
its internal correlations.

Example:

>>> from uncertainties import MeasurementSession, covariance_matrix
>>> session = MeasurementSession()
>>> measured = session.ufloat(10.0, 0.5, tag="measurement")
>>> reading_a = measured                # First complementary reading
>>> reading_b = 20.0 - measured        # Complement: cancels measured error
>>> batch_a = session.dumps(reading_a)  # Saved in its own batch/file
>>> batch_b = session.dumps(reading_b)  # Saved in another batch/file
>>> restored_a = session.loads(batch_a)
>>> restored_b = session.loads(batch_b)
>>> round((restored_a + restored_b).variance, 12)
0.0
>>> covariance_matrix([restored_a, restored_b])
[[0.25, -0.25], [-0.25, 0.25]]

The same batches can be restored in a fresh session object that shares the
same explicit session id; the two restored readings are still reconciled
with each other:

>>> later_session = MeasurementSession(session_id=session.session_id)
>>> again_a = later_session.loads(batch_a)
>>> again_b = later_session.loads(batch_b)
>>> round((again_a + again_b).variance, 12)
0.0
"""

from __future__ import division

import ast
import base64
import json
import os
import pickle
import threading
import uuid
from contextlib import contextmanager

from .core import Variable

# Marker for the persistent ids emitted by the session pickler.  The version
# suffix allows the descriptor format to evolve.
_PID_KIND = "uncertainties.measurement_session.variable/v1"

# Prefix used by the compact string persistent ids that are required for
# pickle protocol 0 (which only supports string persistent ids).
_TOKEN_PREFIX = "uncertainties.measurement_session.token/v1|"

# Thread-local stack of sessions activated with ``with session:``.  The
# module-level :func:`dumps`, :func:`loads`, ... helpers use the active
# session when no explicit session is given.
_thread_local = threading.local()


def _session_stack():
    stack = getattr(_thread_local, "stack", None)
    if stack is None:
        stack = []
        _thread_local.stack = stack
    return stack


def current_session():
    """
    Return the :class:`MeasurementSession` currently activated by a
    ``with MeasurementSession(...) as session:`` block, or ``None``.
    """
    stack = getattr(_thread_local, "stack", None)
    if stack:
        return stack[-1]
    return None


def _resolve_variable_class(class_ref):
    """
    Resolve a ``(module name, qualified name)`` class reference carried by a
    protocol-0 token.  Fall back to :class:`Variable` if it cannot be
    imported (the ordinary case never needs this).
    """
    if not class_ref:
        return Variable
    module_name, qualname = class_ref
    try:
        import importlib

        obj = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        if isinstance(obj, type) and issubclass(obj, Variable):
            return obj
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    return Variable


def _class_reference(cls):
    """Return a picklable ``(module, qualified name)`` reference for cls."""
    return (
        getattr(cls, "__module__", None),
        getattr(cls, "__qualname__", cls.__name__),
    )


class MeasurementSession(object):
    """
    A namespace for one measurement session and its cross-batch persistence.

    A session keeps a registry of the error sources (``Variable`` objects)
    that participate in the expressions persisted through it.  Every
    variable is identified by a stable ``(session_id, source_id)`` pair.
    Serialization through :meth:`dumps`/:meth:`dump` records this identity
    with each variable, and deserialization through :meth:`loads`/:meth:`load`
    reconciles variables with the same identity to a single canonical object
    (when the session already knows the source) or to one reconstructed
    representative shared by all batches restored through this session.

    Arguments:
    ----------
    session_id:
        Optional stable identifier of the measurement session.  When omitted
        a unique id is generated.  Two session objects created with the same
        explicit id share the same identity namespace for descriptors (their
        in-memory registries are nevertheless separate, so restoring several
        batches through one session still reconciles them).

    name:
        Optional human-readable name; defaults to ``session_id``.

    protocol:
        Pickle protocol used by :meth:`dumps` and :meth:`dump`
        [``pickle.HIGHEST_PROTOCOL``].

    Sessions are independent: variables belonging to two different sessions
    never share identity merely because they have the same nominal value,
    standard deviation or tag.

    A session can also be used as a context manager.  Inside the ``with``
    block the session becomes the :func:`current_session`, which is used by
    the module-level :func:`dumps`/:func:`loads` helpers.
    """

    def __init__(self, session_id=None, *, name=None, protocol=pickle.HIGHEST_PROTOCOL):
        if session_id is None:
            session_id = "measurement-session-" + uuid.uuid4().hex
        self.session_id = str(session_id)
        self.name = self.session_id if name is None else str(name)
        self.protocol = protocol

        # Canonical variables keyed by their persistent identity
        # ``(origin_session_id, source_id)``.  The values keep the variables
        # alive for the whole session, so ``id()`` based bookkeeping below
        # cannot be confused by object deallocation.
        self._identities = {}

        # ``id(variable)`` -> persistent identity key, for live variables
        # already known to this session.
        self._object_identity = {}

        # Next source id handed out to a newly encountered variable that is
        # serialized under this session's own id.
        self._next_source_id = 0

        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        _session_stack().append(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack = _session_stack()
        # The session should normally be the top of the stack; remove it
        # defensively by identity.
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] is self:
                del stack[index]
                break
        return False

    def __repr__(self):
        return "<MeasurementSession %r>" % self.name

    # ------------------------------------------------------------------
    # Identity registry
    # ------------------------------------------------------------------

    def _new_identity_locked(self, variable):
        """Assign a fresh ``(this session id, source id)`` identity."""
        self._next_source_id += 1
        key = (self.session_id, self._next_source_id)
        self._object_identity[id(variable)] = key
        self._identities[key] = variable
        return key

    def adopt(self, variable):
        """
        Register a :class:`~uncertainties.core.Variable` (or any
        :class:`~uncertainties.core.AffineScalarFunc` expression, in which
        case all of its error sources are registered) with this session.

        Variables encountered lazily while serializing an expression are
        adopted automatically, so this method is only needed when explicit
        control over source numbering is desired.  Returns ``self``.
        """
        from .core import AffineScalarFunc

        with self._lock:
            if isinstance(variable, Variable):
                candidates = (variable,)
            elif isinstance(variable, AffineScalarFunc):
                candidates = tuple(variable._derivatives.keys())
            else:
                raise TypeError(
                    "MeasurementSession.adopt() expects a Variable or an "
                    "AffineScalarFunc expression, got %r" % type(variable)
                )

            for source in candidates:
                if id(source) not in self._object_identity:
                    self._new_identity_locked(source)
        return self

    # Backward-friendly alias for the common ``register`` wording.
    register = adopt

    def ufloat(self, nominal_value, std_dev=None, tag=None):
        """
        Create a new :class:`~uncertainties.core.Variable` owned by this
        session (same arguments as :func:`uncertainties.ufloat`).

        The returned variable is immediately registered with a stable session
        source identity, so expressions built from it and persisted in
        separate batches are reconciled on restoration.
        """
        variable = Variable(nominal_value, std_dev, tag=tag)
        with self._lock:
            self._new_identity_locked(variable)
        return variable

    # ------------------------------------------------------------------
    # Persistent-id (de)serialization callbacks
    # ------------------------------------------------------------------

    def _persistent_id(self, variable, protocol):
        """Return the pickle persistent id descriptor for ``variable``."""
        with self._lock:
            key = self._object_identity.get(id(variable))
            if key is None:
                # A variable not created/registered through this session
                # (e.g. a plain uncertainties.ufloat() result used in an
                # expression): give it an identity in this session's
                # namespace.
                key = self._new_identity_locked(variable)

            origin_session_id, source_id = key
            nominal = float(variable.nominal_value)
            std_dev = variable._std_dev
            tag = variable.tag
            cls_ref = _class_reference(type(variable))

            if protocol is not None and protocol < 2:
                # Protocol 0 only supports string persistent ids.  The token
                # carries the full descriptor as base64-JSON so that a
                # reconstruction miss still restores the source faithfully.
                payload = json.dumps(
                    [origin_session_id, source_id, nominal, std_dev, tag, cls_ref],
                    ensure_ascii=False,
                    allow_nan=True,
                ).encode("utf-8")
                token = _TOKEN_PREFIX + base64.urlsafe_b64encode(payload).decode(
                    "ascii"
                )
                return token

            return (
                _PID_KIND,
                origin_session_id,
                source_id,
                nominal,
                std_dev,
                tag,
                cls_ref,
            )

    def _resolve_persistent_id(self, pid):
        """Resolve a pickle persistent id back to a canonical Variable."""
        descriptor = self._decode_pid(pid)
        if descriptor is None:
            raise pickle.UnpicklingError(
                "MeasurementSession received an unknown persistent id: %r" % (pid,)
            )

        origin_session_id, source_id, nominal, std_dev, tag, cls_ref = descriptor
        key = (origin_session_id, source_id)

        with self._lock:
            canonical = self._identities.get(key)
            if canonical is not None:
                # Reuse the live canonical source.  This is the key step that
                # reconciles separately restored batches (and links them to
                # the original measurement when it is still known here).
                return canonical

            variable_cls = _resolve_variable_class(cls_ref)
            try:
                restored = variable_cls(nominal, std_dev, tag=tag)
            except TypeError:
                # Subclasses with incompatible constructors: fall back to a
                # plain Variable carrying the same numerical identity.
                restored = Variable(nominal, std_dev, tag=tag)

            self._identities[key] = restored
            self._object_identity[id(restored)] = key
            return restored

    @staticmethod
    def _decode_pid(pid):
        """
        Decode a persistent id as produced by :meth:`_persistent_id`.

        Returns the descriptor tuple
        ``(session_id, source_id, nominal, std_dev, tag, class_ref)`` or
        ``None`` if the pid is not ours.
        """
        if isinstance(pid, tuple):
            if len(pid) == 7 and pid[0] == _PID_KIND:
                return pid[1:]
            return None

        if isinstance(pid, str):
            text = pid
            # Under protocol 0 the C/Python unpickler hands persistent_load()
            # the raw repr() of the string pid (including its quotes).
            if text and text[0] in ("'", '"'):
                try:
                    text = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    pass
            if isinstance(text, str) and text.startswith(_TOKEN_PREFIX):
                try:
                    payload = base64.urlsafe_b64decode(
                        text[len(_TOKEN_PREFIX) :].encode("ascii")
                    )
                    data = json.loads(payload.decode("utf-8"))
                    session_id, source_id, nominal, std_dev, tag, cls_ref = data
                    return (session_id, source_id, nominal, std_dev, tag, cls_ref)
                except (ValueError, TypeError, json.JSONDecodeError):
                    return None
        return None

    # ------------------------------------------------------------------
    # Pickling API (mirrors the standard pickle module)
    # ------------------------------------------------------------------

    def _make_pickler(self, stream, protocol):
        session = self

        class SessionPickler(pickle.Pickler):
            def __init__(self, out_stream, proto):
                super(SessionPickler, self).__init__(out_stream, protocol=proto)
                # The C accelerator pickler does not expose the protocol as
                # a public ``proto`` attribute, so keep our own reference.
                self._session_protocol = proto

            def persistent_id(self, obj):
                if isinstance(obj, Variable):
                    return session._persistent_id(obj, self._session_protocol)
                return None

        return SessionPickler(stream, protocol)

    def _make_unpickler(self, stream):
        session = self

        class SessionUnpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                return session._resolve_persistent_id(pid)

        return SessionUnpickler(stream)

    def dump(self, obj, stream, protocol=None):
        """
        Serialize ``obj`` to a binary file-like ``stream`` (or a path-like
        file name) using this session's identity registry.
        """
        if protocol is None:
            protocol = self.protocol
        opened_here = False
        if isinstance(stream, (str, os.PathLike)):
            stream = open(stream, "wb")
            opened_here = True
        try:
            self._make_pickler(stream, protocol).dump(obj)
        finally:
            if opened_here:
                stream.close()

    def dumps(self, obj, protocol=None):
        """
        Serialize ``obj`` to a ``bytes`` object using this session's
        identity registry.  Each ``Variable`` error source is encoded with
        its stable session identity so that separate ``dumps()`` batches can
        be reconciled by :meth:`loads`.
        """
        import io

        buffer = io.BytesIO()
        self.dump(obj, buffer, protocol=protocol)
        return buffer.getvalue()

    def save(self, obj, path, protocol=None):
        """
        Convenience wrapper around :meth:`dump` that writes to ``path``.
        """
        self.dump(obj, path, protocol=protocol)

    def load(self, stream):
        """
        Restore an object previously serialized with :meth:`dump` (or
        :meth:`save`).  ``stream`` may be a binary file-like object or a
        path-like file name.  Variables sharing a session identity with
        earlier batches restored through this session resolve to the same
        canonical error source.
        """
        opened_here = False
        if isinstance(stream, (str, os.PathLike)):
            stream = open(stream, "rb")
            opened_here = True
        try:
            return self._make_unpickler(stream).load()
        finally:
            if opened_here:
                stream.close()

    def loads(self, data):
        """
        Restore an object from ``bytes`` previously produced by
        :meth:`dumps`.
        """
        import io

        return self.load(io.BytesIO(data))

    def read(self, path):
        """Convenience wrapper around :meth:`load` for a file ``path``."""
        return self.load(path)


# A concise alias matching the wording of the feature request.
Session = MeasurementSession


@contextmanager
def measurement_session(
    session_id=None, *, name=None, protocol=pickle.HIGHEST_PROTOCOL
):
    """
    Context manager yielding a new :class:`MeasurementSession` and activating
    it as :func:`current_session` for the duration of the block.

    Example::

        with measurement_session() as session:
            x = session.ufloat(1.0, 0.1)
            data = session.dumps(x)
    """
    session = MeasurementSession(session_id, name=name, protocol=protocol)
    with session:
        yield session


# ---------------------------------------------------------------------------
# Module-level convenience functions.  When called inside a
# ``with MeasurementSession(...)`` block (or with an explicit ``session``),
# they use session-aware persistence; otherwise they behave exactly like the
# corresponding standard-library pickle functions.
# ---------------------------------------------------------------------------


def dump(obj, stream, protocol=None, *, session=None):
    """Session-aware ``pickle.dump``; falls back to plain pickle."""
    active = session if session is not None else current_session()
    if active is None:
        return pickle.dump(obj, stream, protocol=protocol)
    return active.dump(obj, stream, protocol=protocol)


def dumps(obj, protocol=None, *, session=None):
    """Session-aware ``pickle.dumps``; falls back to plain pickle."""
    active = session if session is not None else current_session()
    if active is None:
        return pickle.dumps(obj, protocol=protocol)
    return active.dumps(obj, protocol=protocol)


def load(stream, *, session=None):
    """Session-aware ``pickle.load``; falls back to plain pickle."""
    active = session if session is not None else current_session()
    if active is None:
        return pickle.load(stream)
    return active.load(stream)


def loads(data, *, session=None):
    """Session-aware ``pickle.loads``; falls back to plain pickle."""
    active = session if session is not None else current_session()
    if active is None:
        return pickle.loads(data)
    return active.loads(data)
