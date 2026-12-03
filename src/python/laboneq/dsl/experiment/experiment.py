# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, NoReturn, final

import attrs
from typing_extensions import deprecated

from laboneq.core.exceptions import LabOneQException
from laboneq.core.types.enums import DSLVersion
from laboneq.core.utilities.dsl_dataclass_decorator import classformatter
from laboneq.dsl.calibration._calibration_info import calibration_info
from laboneq.dsl.enums import (
    AcquisitionType,
    AveragingMode,
    ExecutionType,
    RepetitionMode,
)

from .experiment_signal import ExperimentSignal
from .section import AcquireLoopRt, Case, Match, Section, Sweep

if TYPE_CHECKING:
    from laboneq.core.types.enums.section_timing_mode import SectionTimingMode
    from laboneq.dsl.calibration.calibration import Calibration
    from laboneq.dsl.coprocessor.inventory import CoprocessorInventoryEntry
    from laboneq.dsl.coprocessor.stream import _Stream
    from laboneq.dsl.device.io_units.logical_signal import LogicalSignalRef
    from laboneq.dsl.enums import (
        SectionAlignment,
    )
    from laboneq.dsl.experiment.pulse import Pulse

    from .. import Parameter


def _convert_signals(
    signals: dict[str, ExperimentSignal]
    | list[ExperimentSignal]
    | list[str]
    | list[ExperimentSignal | str]
    | None,
) -> dict[str, ExperimentSignal]:
    if signals is None:
        return {}
    if isinstance(signals, list):
        signals_dict = {}
        for s in signals:
            if isinstance(s, str):
                signals_dict[s] = ExperimentSignal(uid=s)
            else:
                signals_dict[s.uid] = s
        return signals_dict
    return signals


def _convert_coprocessors(coprocessors: list[str] | None) -> list[str]:
    if coprocessors is None:
        return []
    labels = list(coprocessors)
    if len(set(labels)) != len(labels):
        duplicates = {label for label in labels if labels.count(label) > 1}
        raise LabOneQException(
            f"Coprocessor(s) declared more than once: {sorted(duplicates)}."
        )
    return labels


@final
@classformatter
@attrs.define
class Experiment:
    """LabOne Q Experiment.

    Attributes:
        uid (str | None):
            Unique identifier for the experiment.
            If not specified, it will remain `None`.
        name (str):
            A name for the experiment. The name need not be unique.
            Default: `"unnamed"`.
        signals (dict[str, ExperimentSignal] | list[ExperimentSignal | str]):
            Experiment signals.
            Default: `{}`.
        version (DSLVersion):
            Used DSL version.
            Default:
            [DSLVersion.V3_0_0][laboneq.core.types.enums.dsl_version.DSLVersion]
        epsilon (float):
            Epsilon. Not used.
            Default: `0.0`.
        sections (list[Section]):
            Sections defined in the experiment.
            Default: `[]`.

    !!! version-changed "Changed in version 2.61.0"

        Changed the class to be slotted, which prevents the accidental creation of new
        attributes.

    !!! version-removed "Removed in version 2.57.0"

        Removed the `acquire_loop_nt` method that was deprecated in 2.14.0.
        Use `.sweep` outside of an `acquire_loop_rt` instead.

    !!! version-changed "Changed in version 2.54.0"

        The following deprecated methods for saving and loading were removed:

        - `load`
        - `save`
        - `load_signal_map`
        - `save_signal_map`

        Use the `load` and `save` functions from the `laboneq.simple` module instead.
    """

    uid: str | None = attrs.field(default=None)
    name: str = attrs.field(default="unnamed")
    signals: dict[str, ExperimentSignal] = attrs.field(
        factory=dict, converter=_convert_signals
    )
    version: DSLVersion = attrs.field(default=DSLVersion.V3_0_0)
    epsilon: float = attrs.field(default=0.0)
    sections: list[Section] = attrs.field(factory=list)

    coprocessors: list[str] = attrs.field(factory=list, converter=_convert_coprocessors)
    coprocessor_payloads: dict[str, bytes] = attrs.field(factory=dict)
    coprocessor_mappings: dict[str, str | CoprocessorInventoryEntry] = attrs.field(
        factory=dict
    )
    streams: list[_Stream] = attrs.field(factory=list)

    _section_stack: deque[Section] = attrs.field(
        factory=deque, repr=False, order=False, init=False
    )

    def add_signal(
        self, uid: str | None = None, connect_to: LogicalSignalRef | None = None
    ) -> ExperimentSignal:
        """Add an experiment signal to the experiment.

        Arguments:
            uid:
                The unique id of the new experiment signal (optional).
            connect_to:
                The `LogicalSignal` this experiment signal shall be connected to.
                Defaults to None, meaning that there is no connection defined yet.

        Returns:
            signal:
                The created and added signal.

        See also [map_signal][laboneq.dsl.experiment.experiment.Experiment.map_signal].
        """
        if uid is not None and uid in self.signals.keys():
            raise LabOneQException(f"Signal with id {uid} already exists.")
        signal = ExperimentSignal(uid=uid, map_to=connect_to)
        self.signals[signal.uid] = signal
        return signal

    def add_coprocessor(
        self,
        uid: str,
        connect_to: str | CoprocessorInventoryEntry | None = None,
    ) -> str:
        """Add a coprocessor to the experiment.

        Arguments:
            uid:
                The label of the new coprocessor.
            connect_to:
                The device setup's coprocessor this one shall be mapped to, or its
                inventory key. Defaults to None, meaning that there is no mapping
                defined yet.

        Returns:
            uid:
                The label of the added coprocessor.

        See also [map_coprocessor][laboneq.dsl.experiment.experiment.Experiment.map_coprocessor].
        """
        if uid in self.coprocessors:
            raise LabOneQException(f"Coprocessor with id {uid} already exists.")
        self.coprocessors.append(uid)
        if connect_to is not None:
            self.map_coprocessor(uid, connect_to)
        return uid

    def add(self, section: Section):
        """Add a sweep, a section or an acquire loop to the experiment.

        Arguments:
            section: The object to add.
        """
        self._add_section_to_current_section(section)

    def experiment_signals_uids(self) -> list[str]:
        """A list of experiment signal UIDs defined in this experiment.

        Returns:
            signal_uids:
                A list of the UIDs for the signals defined in this
                experiment.
        """
        return list(self.signals.keys())

    def list_experiment_signals(self) -> list[ExperimentSignal]:
        """A list of experiment signals defined in this experiment.

        Returns:
            signals: List of defined experiment signals.
        """
        return list(self.signals.values())

    def is_experiment_signal(self, uid: str) -> bool:
        """Check if an experiment signal is defined for this experiment.

        Arguments:
            uid:
                The unique id of the experiment signal to check for.

        Returns:
            is_experiment_signal:
                `True` if the experiment signal is defined in this
                experiment, `False` otherwise.
        """
        return uid in self.signals.keys()

    def map_signal(self, experiment_signal_uid: str, logical_signal: LogicalSignalRef):
        """Connect an experiment signal to a logical signal.

        In order to relate an experiment signal to a logical signal defined in a
        device setup ([DeviceSetup][laboneq.dsl.device.device_setup.DeviceSetup]),
        you need to make a connection between these two types of signals.

        Arguments:
            experiment_signal_uid:
                The unique id of the experiment signal to be connected.
            logical_signal:
                The logical signal to connect to.

        See also [add_signal][laboneq.dsl.experiment.experiment.Experiment.add_signal].
        """
        if not self.is_experiment_signal(experiment_signal_uid):
            raise LabOneQException(
                f"Unknown experiment signal: {experiment_signal_uid}. Call "
                f"experiment.list_experiment_signals() to get a list of experiment "
                f"signals defined in this experiment. Call experiment.add_signal() to "
                f"add a signal prior to connecting an id to a LogicalSignal. "
            )

        self.signals[experiment_signal_uid].map(logical_signal)

    def map_coprocessor(
        self,
        experiment_coprocessor: str,
        setup_coprocessor: str | CoprocessorInventoryEntry,
    ) -> None:
        """Map a declared coprocessor to an inventory entry (or its key).

        May be called multiple times; last call wins.

        Arguments:
            experiment_coprocessor:
                The label of a coprocessor declared on this experiment.
            setup_coprocessor:
                The device setup's inventory entry, or its key.
        """
        if experiment_coprocessor not in self.coprocessors:
            raise LabOneQException(
                f"map_coprocessor(...): {experiment_coprocessor!r} is not a "
                f"coprocessor of this experiment. "
                f"Available: {sorted(self.coprocessors)}."
            )
        self.coprocessor_mappings[experiment_coprocessor] = setup_coprocessor

    def reset_signal_map(self, signal_map: dict[str, LogicalSignalRef] | None = None):
        """Reset, i.e. disconnect, all defined signal connections and
        apply a new signal map if provided.

        Arguments:
            signal_map: The new signal map to apply.
        """

        for signal in self.signals.values():
            signal.disconnect()
        if signal_map:
            self.set_signal_map(signal_map)

    @property
    def signal_mapping_status(self) -> dict[str, Any]:
        """Get an overview of the signal mapping.

        Returns:
            signal_mapping:
                A dictionary with entries for:

                - `is_all_mapped`:
                    `True` if all experiment signals are mapped to a logical
                    signal, `False` otherwise.
                - `mapped_signals`:
                    A list of experiment signal uids that have a mapping to a
                    logical signal.
                - `not_mapped_signals`:
                    A list of experiment signal uids that have no mapping to a
                    logical signal.
        """
        is_all_mapped = True
        mapped_signals = list()
        not_mapped_signals = list()

        for signal in self.signals.values():
            if signal.is_mapped():
                mapped_signals.append(signal.uid)
            else:
                is_all_mapped = False
                not_mapped_signals.append(signal.uid)
        return {
            "is_all_mapped": is_all_mapped,
            "mapped_signals": mapped_signals,
            "not_mapped_signals": not_mapped_signals,
        }

    def get_signal_map(self) -> dict[str, str]:
        """Return a dictionary of mapped experiment signals.

        Signals that have not yet been mapped are excluded from
        the returned dictionary.

        Returns:
            signals:
                A dictionary of mapped signals. The keys
                are the experiment signal UIDs. The values
                are the logical signal path that the
                experiment signal is mapped to.
        """
        return {
            signal.uid: signal.mapped_logical_signal_path
            for signal in self.signals.values()
            if signal.mapped_logical_signal_path is not None
        }

    def set_signal_map(self, signal_map: dict[str, LogicalSignalRef]):
        """Map experiment signals.

        Arguments:
            signal_map:
                A dictionary of mappings to apply. The keys are
                experiment signal UIDs and the values are
                logical signal references to map them to.
        """
        for signal_uid, logical_signal_ref in signal_map.items():
            signal = self.signals.get(signal_uid)
            if signal is None:
                self._signal_not_found_error(signal_uid, "Cannot apply signal map.")
            signal.map(to=logical_signal_ref)

    # Calibration ....................................

    def _signal_not_found_error(
        self, signal_uid: str, msg: str | None = None
    ) -> NoReturn:
        if msg is None:
            msg = ""
        raise LabOneQException(
            f"Signal with id '{signal_uid}' not found in experiment{': ' if msg else '.'}{msg}"
        )

    def set_calibration(self, calibration: Calibration):
        """Applies the given calibration to the experiment.

        Arguments:
            calibration:
                The calibration to set. Each item within the
                calibration is applied to the corresponding
                elements of the device setup the experiment
                will be executed on.
        """
        for signal_uid, calib_item in calibration.items():
            if calib_item is not None:
                signal = self.signals.get(signal_uid)
                if signal is None:
                    self._signal_not_found_error(
                        signal_uid, "Cannot apply experiment signal calibration."
                    )
                signal.calibration = calib_item

    def get_calibration(self) -> Calibration:
        """Return the current calibration of the experiment.

        Returns:
            calibration:
                The calibration of the experiment. The return
                calibration is built up from the calibration
                items of the device setup the experiment was or
                will be executed on.
        """
        from ..calibration import Calibration

        experiment_signals_calibration = {
            sig.uid: sig.calibration
            for sig in self.signals.values()
            if sig.calibration is not None
        }

        return Calibration(calibration_items=experiment_signals_calibration)

    def reset_calibration(self, calibration: Calibration | None = None):
        """Reset the experiment calibration.

        Resets the signal calibration for all device setup signals
        mapped in this experiment.

        Parameters:
            calibration:
                The calibration to apply after resetting the
                experiment calibration.
                Default: `None`.
        """
        for sig in self.signals.values():
            sig.reset_calibration()
        if calibration:
            self.set_calibration(calibration)

    @deprecated(
        "`Experiment.list_calibratables()` is deprecated."
        " Use `Experiment.get_calibration()` instead.",
        category=FutureWarning,
    )
    def list_calibratables(self) -> dict[str, dict]:
        """Return the calibration status of the experiment signals.

        Returns:
            calibration_status:
                Dictionary keyed by the UID of each experiment signal. Each
                value is a dictionary with the keys:

                - type ([str][]):
                    the class path of `SignalCalibration`.
                - is_calibrated ([bool][]):
                    whether the signal is calibrated.
        """
        return {
            signal.uid: calibration_info(signal.is_calibrated())
            for signal in self.signals.values()
        }

    # Operations .....................................

    def set_node(self, path: str, value: Any):
        """Set the value of an instrument node.

        Arguments:
            path: Path to the node whose value should be set.
            value: Value that should be set.
        """
        current_section = self._peek_section()
        current_section.set_node(path=path, value=value)

    def play(
        self,
        signal,
        pulse,
        amplitude=None,
        phase=None,
        increment_oscillator_phase=None,
        set_oscillator_phase=None,
        length=None,
        pulse_parameters: dict[str, Any] | None = None,
        precompensation_clear: bool | None = None,
        marker=None,
    ):
        """Play a pulse on a signal line.

        Arguments:
            signal (str):
                The unique id of the signal to play the pulse on.
            pulse (Pulse):
                The pulse description of the pulse to be played.
            amplitude (float | Parameter):
                Amplitude the pulse shall be played with. Defaults to
                `None`, meaning that the pulse is played as is.
            length (float | Parameter):
                Length for which the pulse shall be played. Defaults to
                `None`, meaning that the pulse is played for its whole length.
            phase (float):
                The desired baseband phase (baseband rotation) with which the
                pulse shall be played. Given in radians, defaults to `None`,
                meaning that the pulse is played with its phase as defined.
            set_oscillator_phase (float):
                The desired oscillator phase at the start of the played pulse, in radians.
                The phase setting affects the pulse played in this command, and all following pulses.
                Defaults to `None`, meaning no change is made and the phase remains continuous.
            increment_oscillator_phase (float):
                The desired phase increment of the oscillator phase
                at the start of the played pulse, in radians.
                The new, incremented phase affects the pulse played in this command, and all following pulses.
                Defaults to `None`, meaning no change is made and the phase remains continuous.
            pulse_parameters (dict):
                Dictionary with user pulse function parameters (re)binding.
            precompensation_clear (bool):
                Clear the precompensation filter during the pulse.
            marker (dict):
                Dictionary with markers to play. Example: `marker={"marker1": {"enable": True}}`

        !!! note
            The ``pulse_parameters`` values may consist of:

            - `int`, `float`, `complex`, `str`, `bytes`, `bool`, `None` or `laboneq.dsl.Parameter`
            - lists of the above
            - dictionaries of the above with `str` keys

            The lists and dictionaries may be nested and need not have homogeneous value types.
            A `laboneq.dsl.Parameter`, however, must be the pulse parameter value itself: nested
            inside a list or dictionary it is not resolved, and reaches the pulse sampler as the
            `Parameter` object instead of the value of the current sweep step.

            Other value types are not supported by the LabOne Q serializer. To pass a value of
            another type, convert it to a supported one (numpy arrays: `.tolist()`), or serialize
            it to `bytes` and deserialize it inside the pulse sampler.

        !!! note
            If markers are specified but `pulse=None`, a zero amplitude pulse as long as the end of the longest
            marker will be automatically generated.
        """
        current_section = self._peek_section()
        current_section.play(
            signal=signal,
            pulse=pulse,
            amplitude=amplitude,
            phase=phase,
            increment_oscillator_phase=increment_oscillator_phase,
            set_oscillator_phase=set_oscillator_phase,
            length=length,
            pulse_parameters=pulse_parameters,
            precompensation_clear=precompensation_clear,
            marker=marker,
        )

    def delay(
        self,
        signal: str,
        time: float | Parameter,
        precompensation_clear: bool | None = None,
    ):
        """Delay execution of next operation on the given experiment signal.

        Arguments:
            signal:
                The unique id of the signal to delay execution of next operation.
            time:
                The delay time in seconds. The parameter can either be
                given as a float or as a sweep parameter.
            precompensation_clear:
                Clear the precompensation filter during this delay.
        """
        current_section = self._peek_section()
        current_section.delay(
            signal=signal, time=time, precompensation_clear=precompensation_clear
        )

    def reserve(self, signal: str):
        """Reserves an experiment signal for the duration of the active section.

        Reserving an experiment signal in a section means that if there is no
        operation defined on that signal, it is not available for other sections
        as long as the active section is scoped.

        Arguments:
            signal:
                The unique id of the signal to be reserved in the active
                section.
        """
        current_section = self._peek_section()
        current_section.reserve(signal=signal)

    def acquire(
        self,
        signal: str,
        handle: str,
        kernel: Pulse | list[Pulse] | None = None,
        length: float | None = None,
        pulse_parameters: dict[str, Any] | list[dict[str, Any] | None] | None = None,
        acquisition_type: AcquisitionType | None = None,
    ):
        """Acquire a signal and make it available in [Result][laboneq.dsl.result.results.Results].

        Arguments:
            signal: The input signal to acquire data on.
            handle:
                A unique identifier string that allows to retrieve the
                acquired data in the [Result][laboneq.dsl.result.results.Results]
                object.
            kernel: Pulse(s) for filtering the acquired signal.
            length: Integration length for spectroscopy mode.
            pulse_parameters: Dictionary with user pulse function parameters (re)binding.
            acquisition_type:
                Acquisition type for this acquire operation.
                Defaults to the type set in the enclosing real-time loop.
                Supported only on ZQCS.

        !!! version-added "Added in version 27.1.0"
            Added `acquisition_type` parameter that overrides the acquisition type
            set in the real-time loop.
        """
        current_section = self._peek_rt_section()
        current_section.acquire(
            signal=signal,
            handle=handle,
            kernel=kernel,
            length=length,
            pulse_parameters=pulse_parameters,
            acquisition_type=acquisition_type,
        )

    def measure(
        self,
        acquire_signal: str,
        handle: str,
        integration_kernel: Pulse | list[Pulse] | None = None,
        integration_kernel_parameters: dict[str, Any]
        | list[dict[str, Any] | None]
        | None = None,
        integration_length: float | None = None,
        measure_signal: str | None = None,
        measure_pulse: Pulse | None = None,
        measure_pulse_length: float | None = None,
        measure_pulse_parameters: dict[str, Any] | None = None,
        measure_pulse_amplitude: float | None = None,
        acquire_delay: float | None = None,
        reset_delay: float | None = None,
        acquisition_type: AcquisitionType | None = None,
    ):
        """
        Execute a measurement.

        Unifies the optional playback of a measurement pulse, the acquisition of the return signal
        and an optional delay after the signal acquisition.

        For pulsed spectroscopy, set `integration_length` and either `measure_pulse` or `measure_pulse_length`.

        For CW spectroscopy, set only `integration_length` and do not specify the measure signal.

        For multistate discrimination, use lists of equal length for integration_kernel and integration_kernel_parameters.

        For all other measurements, set either length or pulse for both the measure pulse and integration kernel.

        Arguments:
            acquire_signal:
                A string that specifies the signal for the data acquisition.
            handle:
                A string that specifies the handle of the acquired results.
            integration_kernel:
                An optional Pulse object or list of Pulse objects that specifies the kernel(s) for integration.
            integration_kernel_parameters:
                An optional dictionary (or list thereof) that contains pulse parameters for the integration kernel.
            integration_length:
                An optional float that specifies the integration length.
            measure_signal:
                An optional string that specifies the signal to measure.
            measure_pulse:
                An optional Pulse object that specifies the readout pulse for measurement.

                If this parameter is not supplied, no pulse will be played back for the measurement,
                which enables CW spectroscopy on SHFQA instruments.
            measure_pulse_length:
                An optional float that specifies the length of the measurement pulse.
            measure_pulse_parameters:
                An optional dictionary that contains parameters for the measurement pulse.
            measure_pulse_amplitude:
                An optional float that specifies the amplitude of the measurement pulse.
            acquire_delay:
                An optional float that specifies the delay between the acquisition and the measurement.
            reset_delay:
                An optional float that specifies the delay after the acquisition to allow for state relaxation or signal processing.
            acquisition_type:
                Acquisition type for this measurement.
                Defaults to the type set in the enclosing real-time loop.
                Supported only on ZQCS.

        !!! version-added "Added in version 27.1.0"
            Added `acquisition_type` parameter that overrides the acquisition type
            set in the real-time loop.
        """
        current_section = self._peek_section()
        current_section.measure(
            acquire_signal=acquire_signal,
            handle=handle,
            integration_kernel=integration_kernel,
            integration_kernel_parameters=integration_kernel_parameters,
            integration_length=integration_length,
            measure_signal=measure_signal,
            measure_pulse=measure_pulse,
            measure_pulse_length=measure_pulse_length,
            measure_pulse_parameters=measure_pulse_parameters,
            measure_pulse_amplitude=measure_pulse_amplitude,
            acquire_delay=acquire_delay,
            reset_delay=reset_delay,
            acquisition_type=acquisition_type,
        )

    def reset_oscillator_phase(self, signal: str | None = None):
        """Reset the phase of the oscillator on the given signal.

        Arguments:
            signal:
                The unique id of the signal whose oscillator phase
                should be reset. If `None`, all signals of the section will be reset.
        """
        current_section = self._peek_section()
        current_section.reset_oscillator_phase_(signal=signal)

    def call(self, func_name: str | Callable[..., Any], **kwargs):
        """Add a near-time callback function in the execution of the experiment.

        The near-time callback is called by the LabOne Q software as part of
        executing the experiment and in sequence with the other experiment
        operations.

        Arguments:
            func_name:
                The callback function.
            kwargs (dict):
                These arguments are passed to the callback function as is.

        !!! note
            The argument values may consist of:

            - `int`, `float`, `complex`, `str`, `bytes`, `bool`, `None` or `laboneq.dsl.Parameter`
            - lists of the above
            - dictionaries of the above with `str` keys

            The lists and dictionaries may be nested and need not have homogeneous value types.
            A `laboneq.dsl.Parameter`, however, must be the argument value itself: nested inside
            a list or dictionary it is not resolved, and reaches the callback as the `Parameter`
            object instead of the value of the current sweep step.

            Other value types are not supported by the LabOne Q serializer. To pass a value of
            another type, convert it to a supported one (numpy arrays: `.tolist()`), or serialize
            it to `bytes` and deserialize it inside the callback.
        """
        current_section = self._peek_section()
        current_section.call(func_name=func_name, **kwargs)

    # Sections .......................................

    def sweep(
        self,
        parameter: Parameter | list[Parameter],
        execution_type: ExecutionType | None = None,
        uid: str | None = None,
        alignment: SectionAlignment | None = None,
        reset_oscillator_phase: bool = False,
        chunk_count: int = 1,
        auto_chunking: bool = False,
        section_timing_mode: SectionTimingMode | None = None,
    ):
        """Define a sweep section.

        Sections need to open a scope in the following way:

        ``` py
        with exp.sweep(...):
            # here come the operations that shall be executed in the sweep section
        ```

        !!! note
            A near time section cannot be defined in the scope of a real
            time section.

        Arguments:
            uid:
                The unique ID for this section.
            parameter:
                The sweep parameter(s) that is used in this section.
                The argument can be given as a single sweep parameter or a list
                of sweep parameters of equal length. If multiple sweep parameters are given, the
                parameters are executed in parallel in this sweep loop.
            execution_type:
                Defines if the sweep is executed in near time or
                real time. Defaults to
                [ExecutionType.NEAR_TIME][laboneq.core.types.enums.execution_type.ExecutionType.NEAR_TIME].
            alignment:
                Alignment of the operations in the section. Defaults to
                [SectionAlignment.LEFT][laboneq.core.types.enums.section_alignment.SectionAlignment.LEFT].
            reset_oscillator_phase:
                When True, reset all oscillators at the start of
                each step.
            chunk_count:
                The number of chunks to split the sweep into. Defaults to 1.
                If auto chunking is enabled, this will be used as an initial guess.
            auto_chunking:
                If True, the compiler will decide how many chunks to divide this sweep into
                to respect resource limitations of instruments.
            section_timing_mode:
                Controls how the compiler handles timing values that require padding
                to fit the required grid. When set to `SectionTimingMode.STRICT`, the
                compiler raises an error instead of silently padding.
                Defaults to `SectionTimingMode.RELAXED` (silent rounding allowed).

        """
        return Experiment._SweepSectionContext(
            self,
            uid=uid,
            parameters=parameter,
            execution_type=execution_type,
            alignment=alignment,
            reset_oscillator_phase=reset_oscillator_phase,
            chunk_count=chunk_count,
            auto_chunking=auto_chunking,
            section_timing_mode=section_timing_mode,
        )

    class _SweepSectionContext:
        def __init__(
            self,
            experiment,
            uid,
            parameters,
            execution_type,
            alignment,
            reset_oscillator_phase,
            chunk_count,
            auto_chunking,
            section_timing_mode,
        ):
            self.exp = experiment
            args = {"parameters": parameters}
            if uid is not None:
                args["uid"] = uid
            if execution_type is not None:
                args["execution_type"] = execution_type
                if execution_type is ExecutionType.NEAR_TIME:
                    try:
                        parent_section = experiment._peek_rt_section()
                    except LabOneQException:
                        pass
                    else:
                        if parent_section is not None:
                            raise LabOneQException(
                                "Near-time sweep not allowed within real-time context"
                            )

            if alignment is not None:
                args["alignment"] = alignment

            if reset_oscillator_phase is not None:
                args["reset_oscillator_phase"] = reset_oscillator_phase

            args["chunk_count"] = chunk_count
            args["auto_chunking"] = auto_chunking

            if section_timing_mode is not None:
                args["section_timing_mode"] = section_timing_mode

            self.sweep = Sweep(**args)

        def __enter__(self):
            self.exp._push_section(self.sweep)
            if len(self.sweep.parameters) == 1:
                return self.sweep.parameters[0]
            return tuple(self.sweep.parameters)

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exp._pop_and_add_section()

    def acquire_loop_rt(
        self,
        count: int,
        averaging_mode: AveragingMode = AveragingMode.CYCLIC,
        repetition_mode: RepetitionMode = RepetitionMode.FASTEST,
        repetition_time: float | None = None,
        acquisition_type: AcquisitionType = AcquisitionType.INTEGRATION,
        uid: str | None = None,
        reset_oscillator_phase: bool = False,
        section_timing_mode: SectionTimingMode | None = None,
    ):
        """Define an acquire section with averaging in real time.

        Sections need to open a scope in the following way:

        ``` py
        with exp.acquire_loop_rt(...):
            # here come the operations that shall be executed in the acquire_loop_rt section
        ```

        Arguments:
            uid:
                The unique ID for this section.
            count:
                The number of acquire iterations.
            averaging_mode:
                The mode of how to average the acquired data.
                Defaults to [AveragingMode.CYCLIC][laboneq.core.types.enums.averaging_mode.AveragingMode.CYCLIC].
                Further options: [AveragingMode.SEQUENTIAL][laboneq.core.types.enums.averaging_mode.AveragingMode.SEQUENTIAL]
                and [AveragingMode.SINGLE_SHOT][laboneq.core.types.enums.averaging_mode.AveragingMode.SINGLE_SHOT].
                Single shot measurements are always averaged in cyclic mode.
            repetition_mode:
                Defines the shot repetition mode. Defaults to
                [RepetitionMode.FASTEST][laboneq.core.types.enums.repetition_mode.RepetitionMode.FASTEST].
                Further options are
                [RepetitionMode.CONSTANT][laboneq.core.types.enums.repetition_mode.RepetitionMode.CONSTANT]
                and [RepetitionMode.AUTO][laboneq.core.types.enums.repetition_mode.RepetitionMode.AUTO].
            repetition_time:
                This is the shot repetition time in seconds. This
                argument is only required and valid if `repetition_mode` is
                [RepetitionMode.CONSTANT][laboneq.core.types.enums.repetition_mode.RepetitionMode.CONSTANT].
            acquisition_type:
                This is the acquisition type.
                Defaults to [AcquisitionType.INTEGRATION][laboneq.core.types.enums.acquisition_type.AcquisitionType.INTEGRATION].
                Further options are
                [AcquisitionType.SPECTROSCOPY][laboneq.core.types.enums.acquisition_type.AcquisitionType.SPECTROSCOPY],
                [AcquisitionType.DISCRIMINATION][laboneq.core.types.enums.acquisition_type.AcquisitionType.DISCRIMINATION]
                and [AcquisitionType.RAW][laboneq.core.types.enums.acquisition_type.AcquisitionType.RAW].
            reset_oscillator_phase:
                When True, the phase of every oscillator is reset at
                the start of the each step of the acquire loop.
            section_timing_mode:
                Controls how the compiler handles timing values that require padding
                to fit the required grid. When set to `SectionTimingMode.STRICT`, the
                compiler raises an error instead of silently padding.
                Defaults to `SectionTimingMode.RELAXED` (silent rounding allowed).

        !!! note
            When an acquire loop is present in an experiment, it automatically defines the boundary between
            real-time and near-time operations.

            All sections within it and defined without a default execution type will default to real-time execution. Including any
            near-time sections inside it will result in a compilation error.
        """
        return Experiment._AcquireLoopRtSectionContext(
            self,
            uid=uid,
            count=count,
            averaging_mode=averaging_mode,
            repetition_mode=repetition_mode,
            repetition_time=repetition_time,
            acquisition_type=acquisition_type,
            reset_oscillator_phase=reset_oscillator_phase,
            section_timing_mode=section_timing_mode,
        )

    class _AcquireLoopRtSectionContext:
        def __init__(
            self,
            experiment,
            count,
            averaging_mode,
            repetition_mode,
            repetition_time,
            acquisition_type,
            reset_oscillator_phase,
            section_timing_mode,
            uid=None,
        ):
            self.exp = experiment
            kwargs = dict(
                count=count,
                averaging_mode=averaging_mode,
                repetition_mode=repetition_mode,
                repetition_time=repetition_time,
                acquisition_type=acquisition_type,
                reset_oscillator_phase=reset_oscillator_phase,
            )
            if uid is not None:
                kwargs["uid"] = uid
            if section_timing_mode is not None:
                kwargs["section_timing_mode"] = section_timing_mode
            self.acquire_shots = AcquireLoopRt(**kwargs)

        def __enter__(self):
            self.exp._push_section(self.acquire_shots)
            return self.acquire_shots

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exp._pop_and_add_section()

    def section(
        self,
        length: float | None = None,
        alignment: SectionAlignment | None = None,
        uid: str | None = None,
        on_system_grid: bool | None = None,
        play_after: str | Section | list[str | Section] | None = None,
        trigger: dict[str, dict[str, int]] | None = None,
        section_timing_mode: SectionTimingMode | None = None,
    ):
        """Define an section for scoping operations.

        Sections need to open a scope in the following way:

        ``` py
        with exp.section(...):
            # here come the operations that shall be executed in the section
        ```

        !!! note
            A near time section cannot be defined in the scope of a real
            time section.

        Arguments:
            uid:
                The unique ID for this section.
            length:
                The minimal duration of the section in seconds. The
                scheduled section might be slightly longer, as its length is
                rounded to the next multiple of the section timing grid.
                Defaults to `None` which means that the section length is
                derived automatically from the contained operations.
                The parameter can either be given as a float or as a sweep
                parameter ([Parameter][laboneq.dsl.parameter.Parameter]).
            alignment:
                Alignment of the operations in the section. Defaults to
                [SectionAlignment.LEFT][laboneq.core.types.enums.section_alignment.SectionAlignment.LEFT].
            play_after:
                Play this section after the end of the section(s) with the
                given ID(s). Defaults to None.
            trigger:
                Play a pulse a trigger pulse for the duration of this section.
                See below for details.
            on_system_grid:
                If True, the section boundaries are always rounded to the
                system grid, even if the signals would allow for tighter alignment.
            section_timing_mode:
                Controls how the compiler handles timing values that require padding
                to fit the required grid. When set to `SectionTimingMode.STRICT`, the
                compiler raises an error instead of silently padding.
                Defaults to `SectionTimingMode.RELAXED` (silent rounding allowed).

        The individual trigger (a.k.a marker) ports on the device are addressed via the
        experiment signal that is mapped to the corresponding analog port.
        For playing trigger pulses, pass a dictionary via the `trigger` argument. The
        keys of the dictionary must be an ID of an
        [ExperimentSignal][laboneq.dsl.experiment.experiment_signal.ExperimentSignal].
        Each value is another `dict` of the form:

        ``` py
        {"state": value}
        ```

        `value` is a bit field that enables the individual trigger signals (on the
        devices that feature more than a single one).

        ``` py
        {"state": 1}  # raise trigger signal 1
        {"state": 0b10}  # raise trigger signal 2 (on supported devices)
        {"state": 0b11}  # raise both trigger signals
        ```

        As a more complete example, to fire a trigger pulse on the first port associated
        with signal `"drive_line"`, call:

        ``` py
        with exp.section(..., trigger={"drive_line": {"state": 0b01}}):
            ...
        ```

        When trigger signals on the same signal are issued in nested sections, the values
        are ORed.
        """
        return Experiment._SectionSectionContext(
            self,
            uid=uid,
            length=length,
            alignment=alignment,
            play_after=play_after,
            trigger=trigger,
            on_system_grid=on_system_grid,
            section_timing_mode=section_timing_mode,
        )

    class _SectionSectionContext:
        def __init__(
            self,
            experiment,
            uid,
            length=None,
            alignment=None,
            play_after=None,
            trigger=None,
            on_system_grid=None,
            section_timing_mode=None,
        ):
            self.exp = experiment
            args = {}
            if uid is not None:
                args["uid"] = uid
            if length is not None:
                args["length"] = length
            if alignment is not None:
                args["alignment"] = alignment
            if play_after is not None:
                args["play_after"] = play_after
            if trigger is not None:
                args["trigger"] = trigger
            if on_system_grid is not None:
                args["on_system_grid"] = on_system_grid
            if section_timing_mode is not None:
                args["section_timing_mode"] = section_timing_mode

            self.section = Section(**args)

        def __enter__(self):
            self.exp._push_section(self.section)
            return self.section

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exp._pop_and_add_section()

    def _push_section(self, section):
        if section.execution_type is None:
            if self._section_stack:
                parent_section = self._peek_section()
                execution_type = parent_section.execution_type
            else:
                execution_type = ExecutionType.NEAR_TIME
            section.execution_type = execution_type
        self._section_stack.append(section)

    def _pop_and_add_section(self):
        if not self._section_stack:
            raise LabOneQException(
                "Internal error: Section stack should not be empty. Unbalanced push/pop."
            )
        section = self._section_stack.pop()
        self._add_section_to_current_section(section)

    def _add_section_to_current_section(self, section):
        if not self._section_stack:
            self.sections.append(section)
        else:
            current_section = self._section_stack[-1]
            current_section.add(section)

    def _peek_section(self):
        if not self._section_stack:
            raise LabOneQException(
                "No section in experiment. Use 'with your_exp.section(...):' to create a section scope first."
            )
        return self._section_stack[-1]

    def _peek_rt_section(self):
        if not self._section_stack:
            raise LabOneQException(
                "No section in experiment. Use 'with your_exp.section(...):' to create a section scope first."
            )
        for s in reversed(self._section_stack):
            if s.execution_type == ExecutionType.REAL_TIME:
                return s
        raise LabOneQException(
            "No surrounding realtime section in experiment. Use 'with your_exp.acquire_loop_rt(...):' to create a section scope first."
        )

    def accept_section_visitor(self, visitor, sections=None):
        if sections is None:
            sections = self.sections
        for section in sections:
            visitor(section)
            self.accept_section_visitor(visitor, section.sections)

    def match_local(
        self,
        handle: str,
        uid: str | None = None,
        play_after: str | Section | list[str | Section] | None = None,
    ):
        """Define a section which switches between different child sections based
        on a QA measurement on an SHFQC.

        Match needs to open a scope in the following way:

        ``` py
        with exp.match_local(...):
            # here come the different branches to be selected
        ```

        !!! note
            Only subsections of type `Case` are allowed.

        Arguments:
            uid: The unique ID for this section.
            handle: A unique identifier string that allows to retrieve the
                acquired data.
            play_after: Play this section after the end of the section(s) with the
                given ID(s). Defaults to None.

        """
        return Experiment._MatchSectionContext(
            self,
            uid=uid,
            handle=handle,
            user_register=None,
            sweep_parameter=None,
            play_after=play_after,
            local=True,
        )

    def match_global(
        self,
        handle: str,
        uid: str | None = None,
        play_after: str | Section | list[str | Section] | None = None,
    ):
        """Define a section which switches between different child sections based
        on a QA measurement via the PQSC.

        Match needs to open a scope in the following way:

        ``` py
        with exp.match_global(...):
            # here come the different branches to be selected
        ```

        !!! note
            Only subsections of type `Case` are allowed.

        Arguments:
            uid: The unique ID for this section.
            handle: A unique identifier string that allows to retrieve the
                acquired data.
            play_after: Play this section after the end of the section(s) with the
                given ID(s). Defaults to None.

        """
        return Experiment._MatchSectionContext(
            self,
            uid=uid,
            handle=handle,
            user_register=None,
            sweep_parameter=None,
            play_after=play_after,
            local=False,
        )

    class _MatchSectionContext:
        def __init__(
            self,
            experiment,
            uid,
            handle,
            user_register,
            sweep_parameter,
            local,
            play_after=None,
        ):
            self.exp = experiment
            args = {
                "handle": handle,
                "local": local,
                "user_register": user_register,
                "sweep_parameter": sweep_parameter,
            }
            if uid is not None:
                args["uid"] = uid
            if play_after is not None:
                args["play_after"] = play_after

            self.section = Match(**args)

        def __enter__(self):
            self.exp._push_section(self.section)
            return self.section

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exp._pop_and_add_section()

    def match(
        self,
        handle: str | None = None,
        user_register: int | None = None,
        sweep_parameter: Parameter | None = None,
        uid: str | None = None,
        play_after: str | Section | list[str | Section] | None = None,
        local: bool | None = None,
    ):
        """Define a section which switches between different child sections based
        on a QA measurement (using `handle`) or a user register (using `user_register`).

        In case of the QA measurement option, the feedback path (local, or global,
        via PQSC) is determined by the `local` argument.

        Match needs to open a scope in the following way:

        ``` py
        with exp.match(...):
            # here come the different branches to be selected
        ```

        !!! note
            Only subsections of type `Case` are allowed. Exactly one of `handle` or
            `user_register` must be specified, the other one must be None. The user register
            is evaluated only at the beginning of the experiment, not during the experiment,
            and only a few user registers per AWG can be used due to the limited number of
            processor registers.

        Arguments:
            uid: The unique ID for this section.
            handle: A unique identifier string that allows to retrieve the
                acquired data.
            user_register: The user register to use for the match.
            sweep_parameter: The sweep_parameter to use for the match.
            play_after: Play this section after the end of the section(s) with the
                given ID(s). Defaults to None.
            local: Selects whether the feedback path should be local
                (exclusively on an SHFQC) or global via PQSC. Defaults to `None`,
                which lets the LabOne Q compiler to choose the shortest path
                given device constraints.

        """
        return Experiment._MatchSectionContext(
            self,
            uid=uid,
            handle=handle,
            user_register=user_register,
            sweep_parameter=sweep_parameter,
            play_after=play_after,
            local=local,
        )

    def case(
        self,
        state: int,
        uid: str | None = None,
        section_timing_mode: SectionTimingMode | None = None,
    ):
        """Define a section which plays after matching with the given value to the
        result of a QA measurement.

        Case needs to open a scope in the following way:

        ``` py
        with exp.case(...):
            # here come the operations that shall be executed in the section
        ```

        !!! note
            No subsections are allowed, only [play][laboneq.dsl.experiment.experiment.Experiment.play]
            and [delay][laboneq.dsl.experiment.experiment.Experiment.delay].

        Arguments:
            uid: The unique ID for this section.
            state: The state that this section is executed for.
            section_timing_mode:
                Controls how the compiler handles timing values that require padding
                to fit the required grid. When set to `SectionTimingMode.STRICT`, the
                compiler raises an error instead of silently padding.
                Defaults to `SectionTimingMode.RELAXED` (silent rounding allowed).
        """
        if not isinstance(self._peek_section(), Match):
            raise LabOneQException("Case section must be inside a Match section")
        return Experiment._CaseSectionContext(
            self,
            uid=uid,
            state=state,
            section_timing_mode=section_timing_mode,
        )

    class _CaseSectionContext:
        def __init__(
            self,
            experiment,
            uid,
            state,
            section_timing_mode=None,
        ):
            self.exp = experiment
            args = {"state": state}
            if uid is not None:
                args["uid"] = uid
            if section_timing_mode is not None:
                args["section_timing_mode"] = section_timing_mode

            self.section = Case(**args)

        def __enter__(self):
            self.exp._push_section(self.section)
            return self.section

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exp._pop_and_add_section()

    @staticmethod
    def _all_subsections(section: Section):
        retval = [section]
        for s in section.sections:
            retval.extend(Experiment._all_subsections(s))

        return retval

    def all_sections(self) -> list[Section]:
        """Return a list of all sections contained within this experiment.

        The list includes sections recursively, so all subsections are
        included to.

        Returns:
            sections:
                A list of all sections from this experiment.
        """
        retval = []
        for s in self.sections:
            retval.extend(Experiment._all_subsections(s))
        return retval

    def _traverse(self) -> Iterator[Section]:
        staq: deque[Section] = deque(self.sections)

        while len(staq):
            sec = staq.pop()
            yield sec
            staq.extendleft(sec.sections)

    def get_rt_acquire_loop(self) -> AcquireLoopRt | None:
        """Return the real-time acquire loop object."""
        for node in self._traverse():
            if isinstance(node, AcquireLoopRt):
                return node
        return None
