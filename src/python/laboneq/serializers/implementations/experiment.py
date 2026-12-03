# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from laboneq.core.types.enums.dsl_version import DSLVersion
from laboneq.dsl.experiment.experiment import Experiment
from laboneq.serializers._cache import create_caches
from laboneq.serializers._legacy.classic import LabOneQClassicSerializer
from laboneq.serializers.base import VersionedClassSerializer
from laboneq.serializers.implementations._models._calibration import (
    remove_high_pass_clearing,
)
from laboneq.serializers.implementations._models._coprocessor import (
    StreamModel,
    structure_payloads,
    unstructure_payloads,
)
from laboneq.serializers.implementations._models._experiment import (
    AllSectionModel,
    ExperimentSignalModel,
    _convert_pulse_parameter_model_v4_to_v5,
    make_converter,
)
from laboneq.serializers.serializer_registry import serializer

if TYPE_CHECKING:
    from laboneq.serializers.types import (
        DeserializationOptions,
        JsonSerializableType,
        SerializationOptions,
    )

_logger = logging.getLogger(__name__)
_converter = make_converter()


@serializer(types=Experiment, public=True)
class ExperimentSerializer(VersionedClassSerializer[Experiment]):
    SERIALIZER_ID = "laboneq.serializers.implementations.ExperimentSerializer"
    VERSION = 7

    @classmethod
    def to_dict(
        cls, obj: Experiment, options: SerializationOptions | None = None
    ) -> JsonSerializableType:
        from laboneq.dsl.coprocessor.inventory import CoprocessorInventoryEntry

        # The streams are serialized before the sections, so that the identity
        # caches are populated when a _Send / _MarkStale / _Expect /
        # DoUntilSection node resolves its $ref. Variables and Pulses are
        # cached transitively via the stream field accessors.
        with create_caches():
            streams_d = [
                _converter.unstructure(stream, StreamModel) for stream in obj.streams
            ]
            mappings_d = {
                label: (
                    target.key
                    if isinstance(target, CoprocessorInventoryEntry)
                    else target
                )
                for label, target in obj.coprocessor_mappings.items()
            }
            sections = [
                _converter.unstructure(section, AllSectionModel)
                for section in obj.sections
            ]

        return {
            "__serializer__": cls.serializer_id(),
            "__version__": cls.version(),
            "__data__": {
                "uid": obj.uid,
                "name": obj.name,
                "signals": {
                    k: _converter.unstructure(v, ExperimentSignalModel)
                    for k, v in obj.signals.items()
                },
                "version": _converter.unstructure(obj.version),
                "epsilon": obj.epsilon,
                "sections": sections,
                "coprocessors": list(obj.coprocessors),
                "coprocessor_payloads": unstructure_payloads(obj.coprocessor_payloads),
                "coprocessor_mappings": mappings_d,
                "streams": streams_d,
            },
        }

    @classmethod
    def from_dict_v7(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ) -> Experiment:
        data = serialized_data["__data__"]

        # Reconstruct the streams (which materialize and cache the Variables and
        # Pulses bound to their field accessors) before the sections — the same
        # order as serialization, so every $ref resolves from cache.
        with create_caches():
            streams = [
                _converter.structure(sd, StreamModel) for sd in data.get("streams", [])
            ]
            sections = [
                _converter.structure(section, AllSectionModel)
                for section in data["sections"]
            ]

        return Experiment(
            uid=data["uid"],
            name=data["name"],
            signals={
                k: _converter.structure(v, ExperimentSignalModel)
                for k, v in data["signals"].items()
            },
            version=_converter.structure(data["version"], DSLVersion),
            epsilon=data["epsilon"],
            sections=sections,
            coprocessors=data.get("coprocessors", []),
            coprocessor_payloads=structure_payloads(
                data.get("coprocessor_payloads", {})
            ),
            coprocessor_mappings=dict(data.get("coprocessor_mappings", {})),
            streams=streams,
        )

    @classmethod
    def from_dict_v6(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ) -> Experiment:
        # Version 7 adds the optional argument `acquisition_type` of `acquire`.
        # Since the argument is optional, releases that read up to version 6
        # would load version 7 data, but drop `acquisition_type` without a
        # warning, resulting in a different experiment.
        return cls.from_dict_v7(serialized_data, options)

    @classmethod
    def from_dict_v5(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ) -> Experiment:
        serialized_data = serialized_data["__data__"]
        with create_caches():
            sections = [
                _converter.structure(section, AllSectionModel)
                for section in serialized_data["sections"]
            ]
        return Experiment(
            uid=serialized_data["uid"],
            name=serialized_data["name"],
            signals={
                k: _converter.structure(v, ExperimentSignalModel)
                for k, v in serialized_data["signals"].items()
            },
            version=_converter.structure(serialized_data["version"], DSLVersion),
            epsilon=serialized_data["epsilon"],
            sections=sections,
            # HQCS fields default to empty when loading pre-v6 payloads.
        )

    @classmethod
    def _replace_pulse_parameters_v4(cls, section_data: list):
        """Convert pulse parameters from v4 to v5."""
        for section in section_data:
            if isinstance(
                section_pulse_parameters := section.get("pulse_parameters"), dict
            ):
                section["pulse_parameters"] = _convert_pulse_parameter_model_v4_to_v5(
                    section_pulse_parameters
                )
            if isinstance(pulse := section.get("pulse"), dict) and (
                (pulse_parameters := pulse.get("pulse_parameters")) is not None
            ):
                # pulse sections that are stored as references don't contain
                # the 'pulse_parameters' key
                section["pulse"]["pulse_parameters"] = (
                    _convert_pulse_parameter_model_v4_to_v5(pulse_parameters)
                )
            if isinstance(children := section.get("children"), list):
                cls._replace_pulse_parameters_v4(children)

    @classmethod
    def from_dict_v4(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ):
        se = serialized_data["__data__"]
        cls._replace_pulse_parameters_v4(se["sections"])
        return cls.from_dict_v5(serialized_data, options)

    @classmethod
    def _add_auto_chunking_v3(cls, section_data: list):
        for section in section_data:
            if section["_type"] == "Sweep":
                section["auto_chunking"] = False
            if isinstance(children := section.get("children"), list):
                cls._add_auto_chunking_v3(children)

    @classmethod
    def from_dict_v3(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ):
        se = serialized_data["__data__"]
        cls._add_auto_chunking_v3(se["sections"])
        return cls.from_dict_v4(serialized_data, options)

    @classmethod
    def _replace_acquire_loop_nt_with_sweep_v2(
        cls, section_data: list, ctx: dict | None = None
    ):
        if ctx is None:
            ctx = {"acquire_loop_nt_count": 0}
        for section in section_data:
            if section["_type"] == "AcquireLoopNt":
                _logger.warning(
                    f"Converting AcquireLoopNt {section['uid']!r} from serialized experiment (version 2) to"
                    " a Sweep. The conversion drops the 'averaging_mode' from the AcquireLoopNt."
                    " AcquireLoopNt was removed from LabOne Q in version 2.57.0."
                )
                section["_type"] = "Sweep"
                del section["averaging_mode"]
                count = section.pop("count")
                if count is None:
                    # Default count to 1. LinearSweepParameter rejects None as a count
                    # or stop value.
                    count = 1
                section["parameters"] = [
                    {
                        "_type": "LinearSweepParameter",
                        "uid": f"acquire_loop_nt_par_{ctx['acquire_loop_nt_count']}",
                        "start": 0,
                        "stop": count - 1,
                        "count": count,
                    }
                ]
                ctx["acquire_loop_nt_count"] += 1
            if isinstance(children := section.get("children"), list):
                cls._replace_acquire_loop_nt_with_sweep_v2(children, ctx=ctx)

    @classmethod
    def _remove_high_pass_clearing_v2(cls, signal_data: dict):
        for signal_uid, signal_info in signal_data.items():
            calibration_info = signal_info.get("calibration")
            remove_high_pass_clearing(signal_uid, calibration_info, _logger)

    @classmethod
    def from_dict_v2(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ):
        se = serialized_data["__data__"]
        cls._replace_acquire_loop_nt_with_sweep_v2(se["sections"])
        cls._remove_high_pass_clearing_v2(se["signals"])
        return cls.from_dict_v3(serialized_data, options)

    @classmethod
    def from_dict_v1(
        cls,
        serialized_data: JsonSerializableType,
        options: DeserializationOptions | None = None,
    ) -> Experiment:
        return LabOneQClassicSerializer.from_dict_v1(serialized_data, options)
