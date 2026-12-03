# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import attrs
from typing_extensions import deprecated

from laboneq.core import path as qct_path
from laboneq.core.exceptions import LabOneQException
from laboneq.core.utilities.dsl_dataclass_decorator import classformatter
from laboneq.data.setup_descriptions import SetupDescription
from laboneq.dsl.calibration import Calibration
from laboneq.dsl.calibration._calibration_info import calibration_info
from laboneq.dsl.device import _device_setup_modifier as setup_modifier
from laboneq.dsl.device._calibration_mediator import CalibrationMediator
from laboneq.dsl.device.connection_builder import DeviceSetupInternalException
from laboneq.dsl.device.logical_signal_group import LogicalSignalGroup
from laboneq.dsl.device.physical_channel_group import PhysicalChannelGroup
from laboneq.dsl.device.servers import DataServer

from ._device_setup_generator import _DeviceSetupGenerator

if TYPE_CHECKING:
    from laboneq.data.instrument_topology import InstrumentTopology
    from laboneq.data.setup_descriptions import SetupDescription
    from laboneq.dsl import quantum
    from laboneq.dsl.calibration.signal_calibration import SignalCalibration
    from laboneq.dsl.coprocessor.inventory import CoprocessorInventoryEntry
    from laboneq.dsl.device.connection import InternalConnection, SignalConnection
    from laboneq.dsl.device.logical_signal_group import LogicalSignal

    from ._device_setup_generator import (
        ConnectionsType,
        DataServersType,
        InstrumentsType,
    )
    from .instrument import Instrument


@classformatter
@attrs.define
class DeviceSetup:
    """Data object describing the device setup of a QCCS system.

    Attributes:
        uid (str): Unique identifier of the setup.
        servers (dict[str, DataServer]): Servers of the device setup.
        instruments (list[Instrument]): Instruments of the device setup.
            Instruments must have unique UIDs.
        physical_channel_groups (dict[str, PhysicalChannelGroup]): Physical channels of this device setup, by name of the device.
        logical_signal_groups (dict[str, LogicalSignalGroup]): Logical signal groups of this device setup, by name of the group.
        qubits (dict[str, quantum.QuantumElement]): Experimental: Qubits of this device setup, by the name of the qubit.
            Qubits are generated from the descriptor `qubits` section.
        setup_description (SetupDescription | None): Hardware-generation-tagged
            opaque setup description, or `None` if no description is attached.
        coprocessors (dict[str, CoprocessorInventoryEntry]): Coprocessor inventory
            advertised by the system, by coprocessor key.

    !!! version-removed "Removed in version 26.10.0"

        Removed support for the deprecated `instrument_list` section of the setup
        descriptor. Use `instruments` instead.

    !!! version-changed "Changed in version 2.61.0"

        Changed the class to be slotted, which prevents the accidental creation of new
        attributes.

    !!! version-changed "Changed in version 2.54.0"

        The following deprecated methods for saving and loading were removed:

        - `save`
        - `load`
        - `dumps`

        Use the `load` and `save` methods from the `laboneq.serializers` module instead.
    """

    uid: str = attrs.field(default="unknown")
    servers: dict[str, DataServer] = attrs.field(factory=dict)
    instruments: list[Instrument] = attrs.field(factory=list)
    physical_channel_groups: dict[str, PhysicalChannelGroup] = attrs.field(factory=dict)
    logical_signal_groups: dict[str, LogicalSignalGroup] = attrs.field(factory=dict)
    qubits: dict[str, quantum.QuantumElement] = attrs.field(factory=dict)
    setup_description: SetupDescription | None = attrs.field(default=None, repr=False)
    coprocessors: dict[str, CoprocessorInventoryEntry] = attrs.field(
        factory=dict, repr=False
    )

    #: Base URL of the LabOne Q controller service this setup dispatches to,
    #: carried over from an instrument topology served by that service.
    controller_service_url: str | None = attrs.field(default=None, init=False)

    #: Mediators responsible for coupling calibration of physical channel and its mapped logical signals
    _calibration_mediators: dict[str, CalibrationMediator] = attrs.field(init=False)

    @_calibration_mediators.default
    def _initialize_mediators(self):
        mediators: dict[str, CalibrationMediator] = {}
        for group in self.logical_signal_groups.values():
            for logical_signal in group.logical_signals.values():
                pc = logical_signal.physical_channel
                if pc is None:
                    raise ValueError(
                        "Found a logical signal not connected to any physical "
                        "channel. Make sure you are constructing "
                        "`DeviceSetup` using its `classmethod` constructors and "
                        "not with its class constructor."
                    )
                mediator = mediators.get(pc.uid, CalibrationMediator(pc))
                mediator.add_logical_signal(logical_signal)
                mediators[pc.uid] = mediator
        return mediators

    def add_dataserver(
        self, host: str, port: int | str, uid: str = "zi_server", api_level: int = 6
    ):
        """Add a dataserver to the DeviceSetup.

        Args:
            host: Hostname of the dataserver.
            port: Port of the dataserver.
            uid: UID of the dataserver.
            api_level: API level of the dataserver.

        Raises:
            LabOneQException: Dataserver already exists.
        """
        try:
            setup_modifier.add_dataserver(
                self, DataServer(uid=uid, host=host, port=port, api_level=api_level)
            )
        except DeviceSetupInternalException as e:
            raise LabOneQException(str(e)) from e

    def add_instruments(self, *instruments: Instrument):
        """Add instruments to the device setup.

        Instruments must have an unique UID and Zurich Instruments instruments
        must have an address.

        An instrument reached through a LabOne data server requires at least one
        dataserver to be defined. If only one dataserver exists, such instruments are
        automatically connected to it, otherwise the respective dataserver UID
        must be defined in the instrument class itself.

        Args:
            instruments: Instruments to add to the setup.

        Raises:
            LabOneQException:

                - If an instrument with the same UID already exists.
                - The instrument needs a dataserver and none is defined in the setup.
                - Instrument is missing `uid` or `address`.
        """
        try:
            for instrument in instruments:
                setup_modifier.add_instrument(self, instrument)
        except DeviceSetupInternalException as e:
            raise LabOneQException(str(e)) from e

    def add_connections(
        self,
        instrument: str,
        *connections: SignalConnection | InternalConnection,
    ):
        """Add connections to the instrument.

        Instrument ports cannot have two different type of signals.
        Signal names must be unique.

        Args:
            instrument: UID of the instrument to add the connections to.
            connections: Connections to add.

        Raises:
            LabOneQException: Connection information is wrong or the given
                instrument does not support the connection.
        """
        if not connections:
            raise LabOneQException("Need at least one connection")
        try:
            for connection in connections:
                setup_modifier.add_connection(self, instrument, connection)
        except DeviceSetupInternalException as e:
            raise LabOneQException(str(e)) from e

    def instrument_by_uid(self, uid: str) -> Instrument | None:
        """Get an instrument by its uid.

        Args:
            uid (str): UID of the instrument.

        Returns:
            Instrument with the given UID, or `None` if no such instrument was found.
        """
        return next((i for i in self.instruments if i.uid == uid), None)

    def logical_signal_by_uid(self, uid: str) -> LogicalSignal:
        """Get logical signal by uid.

        Args:
            uid: UID of the signal.

        Returns:
            Logical signal with the UID.

        Raises:
            KeyError: Logical signal UID was not found.
        """
        for grp in self.logical_signal_groups.values():
            for sig in grp.logical_signals.values():
                if uid == sig.uid:
                    return sig
        raise KeyError(f"Logical signal UID '{uid}' not found.")

    def _set_calibration(
        self,
        calibration_item: SignalCalibration,
        root_collection: dict[str, Any],
        path_elements: list[str],
        path: str,
    ):
        if calibration_item is None:
            return
        group_name = path_elements.pop(0)
        signal_name = path_elements.pop(0)
        group = root_collection.get(group_name)
        if not group:
            raise LabOneQException(
                f"group '{group_name}' not found. Available groups: {', '.join(root_collection)}"
            )
        if isinstance(group, LogicalSignalGroup):
            signal = group.logical_signals.get(signal_name)
            if not signal:
                raise LabOneQException(f"Logical signal '{signal_name}' not found.")
            signal.calibration = calibration_item
        elif isinstance(group, PhysicalChannelGroup):
            channel = group.channels.get(signal_name)
            if not channel:
                raise LabOneQException(f"Channel '{signal_name}' not found.")
            channel.calibration = calibration_item
        else:
            raise LabOneQException(
                f"No logical signal or physical channel found at {path}"
            )

    def set_calibration(self, calibration: Calibration):
        """Set the calibration of the device setup.

        Args:
            calibration (Calibration): Calibration object containing the keys of the individual settings.
        """
        for path in calibration.calibration_items.keys():
            path_elements = path.split(qct_path.Separator)
            if len(path_elements) > 0 and path_elements[0] == "":
                path_elements.pop(0)
            top_level_element = path_elements.pop(0)

            target: dict[str, Any]
            if top_level_element == qct_path.LogicalSignalGroups_Path:
                target = self.logical_signal_groups
            elif top_level_element == qct_path.PhysicalChannelGroups_Path:
                target = self.physical_channel_groups
            elif top_level_element in self.logical_signal_groups:
                target = self.logical_signal_groups
                path_elements.insert(0, top_level_element)
            else:
                raise LabOneQException(
                    f"Unable to set calibration for '{path}', '{top_level_element}' is not known."
                    f" Available: {qct_path.LogicalSignalGroups_Path}, {qct_path.PhysicalChannelGroups_Path},"
                    f" {', '.join(self.logical_signal_groups)}"
                )

            self._set_calibration(
                calibration_item=calibration.calibration_items[path],
                root_collection=target,
                path_elements=path_elements,
                path=path,
            )

    def _get_logical_signal_calibration(self, rel_path_stack, orig_path):
        if len(rel_path_stack) != 2:
            raise LabOneQException(f"No calibration found at {orig_path}.")

        ls_group, logical_signal = rel_path_stack

        if ls_group not in self.logical_signal_groups:
            raise LabOneQException(
                f"No logical signal group found with id {logical_signal}."
            )
        if (
            logical_signal
            not in self.logical_signal_groups[ls_group].logical_signals.keys()
        ):
            raise LabOneQException(
                f"No logical signal found with id {logical_signal} in group {ls_group}."
            )
        addressed_item = self.logical_signal_groups[ls_group].logical_signals[
            logical_signal
        ]

        return addressed_item.calibration

    def _get_physical_channel_calibration(self, rel_path_stack, orig_path):
        if len(rel_path_stack) != 2:
            raise LabOneQException(f"No calibration found at {orig_path}.")

        pc_group, physical_channel = rel_path_stack

        if pc_group not in self.physical_channel_groups:
            raise LabOneQException(
                f"No physical channel group found with id {pc_group}."
            )
        if (
            physical_channel
            not in self.physical_channel_groups[pc_group].channels.keys()
        ):
            raise LabOneQException(
                f"No physical channel found with id {physical_channel} in group {pc_group}."
            )
        addressed_item = self.physical_channel_groups[pc_group].channels[
            physical_channel
        ]

        return addressed_item.calibration

    def _get_calibration(self, path):
        path_stack = qct_path.split(path)
        if len(path_stack) == 0:
            raise LabOneQException(f"No calibration found at {path}.")

        root, *rest = path_stack
        if root == qct_path.LogicalSignalGroups_Path:
            return self._get_logical_signal_calibration(rest, path)
        if root == qct_path.PhysicalChannelGroups_Path:
            return self._get_physical_channel_calibration(rest, path)
        raise LabOneQException(f"No calibration found at {path}.")

    def get_calibration(self, path: str | None = None) -> Calibration:
        """Retrieve the calibration of a specific path.

        Args:
            path (str):
                Path of the calibration information.
                If `path` is not given, full calibration is returned.

        Returns:
            calibration:
                Calibration object of the device setup.
        """
        if path is not None:
            return self._get_calibration(path)

        lsgs_calibration: dict[str, Any] = dict()
        for lsg in self.logical_signal_groups.values():
            lsgs_calibration = {**lsgs_calibration, **lsg.get_calibration()}

        pcgs_calibration: dict[str, Any] = dict()
        for pcg in self.physical_channel_groups.values():
            pcgs_calibration = {**pcgs_calibration, **pcg.get_calibration()}

        calibration = Calibration(
            calibration_items={**lsgs_calibration, **pcgs_calibration}
        )
        return calibration

    def reset_calibration(self, calibration: Calibration | None = None):
        """Reset the calibration of all logical signals and instruments."""
        for physical_channel in self.physical_channel_groups.values():
            physical_channel.reset_calibration()
        for logical_signal_group in self.logical_signal_groups.values():
            logical_signal_group.reset_calibration()
        if calibration:
            self.set_calibration(calibration)

    @deprecated(
        "`DeviceSetup.list_calibratables()` is deprecated."
        " Use `DeviceSetup.get_calibration()` instead.",
        category=FutureWarning,
    )
    def list_calibratables(self):
        """Return the calibration status of the logical signals and physical channels.

        Returns:
            calibration_status (dict):
                Dictionary keyed by the path of each logical signal and physical
                channel. Each value is a dictionary with the keys `type`, the
                class path of `SignalCalibration`, and `is_calibrated`, whether
                the signal is calibrated.
        """
        signals = [
            *(
                logical_signal
                for logical_signal_group in self.logical_signal_groups.values()
                for logical_signal in logical_signal_group.logical_signals.values()
            ),
            *(
                channel
                for physical_channel_group in self.physical_channel_groups.values()
                for channel in physical_channel_group.channels.values()
            ),
        ]
        return {
            signal.path: calibration_info(signal.is_calibrated()) for signal in signals
        }

    @classmethod
    def from_descriptor(
        cls,
        yaml_text: str,
        server_host: str | None = None,
        server_port: str | int | None = None,
        setup_name: str | None = None,
    ) -> DeviceSetup:
        """Construct the device setup from a YAML descriptor.

        Args:
            yaml_text (str): YAML file containing the device description.
            server_host (str): Server host of the setup that should be created.
            server_port (str): Port of the server that should be created.
            setup_name (str): Name of the setup that should be created.
        """
        ds = _DeviceSetupGenerator.from_descriptor(
            yaml_text, server_host, server_port, setup_name
        )
        return ds

    @classmethod
    def from_yaml(
        cls,
        filepath,
        server_host: str | None = None,
        server_port: str | int | None = None,
        setup_name: str | None = None,
    ) -> DeviceSetup:
        """Construct the device setup from a YAML file.

        Args:
            filepath (str): Path to the YAML file containing the device description.
            server_host (str): Server host of the setup that should be created.
            server_port (str): Port of the server that should be created.
            setup_name (str): Name of the setup that should be created.
        """
        ds = _DeviceSetupGenerator.from_yaml(
            filepath, server_host, server_port, setup_name
        )
        return ds

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        server_host: str | None = None,
        server_port: str | int | None = None,
        setup_name: str | None = None,
    ) -> DeviceSetup:
        """Construct the device setup from a Python dictionary.

        Args:
            data: Device setup data.
            server_host: Server host of the setup that should be created.
            server_port: Port of the server that should be created.
            setup_name: Name of the setup that should be created.
        """
        ds = _DeviceSetupGenerator.from_dicts(
            instruments=data.get("instruments"),
            connections=data.get("connections"),
            dataservers=data.get("dataservers"),
            server_host=server_host,
            server_port=server_port,
            setup_name=setup_name,
        )
        return ds

    @classmethod
    def from_dicts(
        cls,
        *,
        instruments: InstrumentsType | None = None,
        connections: ConnectionsType | None = None,
        dataservers: DataServersType | None = None,
        server_host: str | None = None,
        server_port: str | int | None = None,
        setup_name: str | None = None,
    ) -> DeviceSetup:
        """Construct the device setup from Python dicts, same structure as yaml

        Args:
            instruments (dict):
                List of instruments in the setup
            connections (dict):
                Connections between devices
            dataservers:
                Dataservers in the setup.
            server_host:
                Server host of the setup that should be created.
            server_port:
                Port of the server that should be created.
            setup_name:
                Name of the setup that should be created.

        !!! version-removed "Removed in version 26.10.0"

            Removed the deprecated `instrument_list` argument. Use `instruments` instead.
        """
        ds = _DeviceSetupGenerator.from_dicts(
            instruments=instruments,
            connections=connections,
            dataservers=dataservers,
            server_host=server_host,
            server_port=server_port,
            setup_name=setup_name,
        )
        return ds

    @classmethod
    def from_instrument_topology(
        cls,
        instrument_topology: InstrumentTopology,
        uid: str | None = None,
    ) -> DeviceSetup:
        """Construct the device setup from an instrument topology.

        Args:
            instrument_topology: Instrument topology describing servers,
                instruments, and connections.
            uid: Name of the setup that should be created.
        """
        ds = _DeviceSetupGenerator.from_instrument_topology(
            instrument_topology=instrument_topology,
            uid=uid,
        )
        return ds
