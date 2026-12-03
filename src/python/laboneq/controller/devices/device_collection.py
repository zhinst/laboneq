# Copyright 2022 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Coroutine, Iterator
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any

from laboneq._rust.utils import device_setup_fingerprint
from laboneq.controller.constants import DEFAULT_TIMEOUT_S
from laboneq.controller.devices.async_support import (
    DataServerConnection,
    DataServerConnections,
    _gather,
)
from laboneq.controller.devices.device_base import DeviceBase
from laboneq.controller.devices.device_factory import DeviceFactory
from laboneq.controller.devices.device_setup_dao import DeviceSetupDAO, ServerQualifier
from laboneq.controller.devices.device_utils import prepare_emulator_state
from laboneq.controller.utilities.exception import LabOneQControllerException
from laboneq.controller.utilities.for_each import for_each

if TYPE_CHECKING:
    from laboneq.controller.devices.node_control import (
        NodeControlBase,
    )
    from laboneq.controller.devices.zi_emulator import EmulatorState
    from laboneq.controller.versioning import SetupCaps
    from laboneq.dsl.device.device_setup import DeviceSetup


SUPPRESSED_WARNINGS = frozenset(
    {
        "AWGDIOTIMING",  # SVT-120, has no consequence for LabOne Q usage of DIO.
    }
)


_logger = logging.getLogger(__name__)


class DeviceCollection:
    def __init__(
        self,
        device_setup: DeviceSetup,
        setup_caps: SetupCaps,
        ignore_version_mismatch: bool = False,
    ):
        self._ds = DeviceSetupDAO(
            device_setup=device_setup,
            ignore_version_mismatch=ignore_version_mismatch,
            setup_caps=setup_caps,
        )

        self._device_setup_fingerprint = device_setup_fingerprint(
            self._ds.fingerprint_setup
        )
        if self._ds.has_uhf and self._ds.has_qhub:
            raise LabOneQControllerException("Gen1 setup with QHub is not supported.")
        self._emulator_state: EmulatorState | None = None
        self._ignore_version_mismatch = ignore_version_mismatch
        self._timeout_s: float = DEFAULT_TIMEOUT_S
        self._data_servers = DataServerConnections()
        self._devices: dict[str, DeviceBase] = {}
        self._reported_error_counts: dict[str, int] = {}

    @property
    def device_setup_fingerprint(self) -> str:
        return self._device_setup_fingerprint

    @property
    def emulator_state(self) -> EmulatorState:
        if self._emulator_state is None:
            self._emulator_state = prepare_emulator_state(self._ds)
        return self._emulator_state

    @property
    def devices(self) -> dict[str, DeviceBase]:
        return self._devices

    @property
    def all(self) -> Iterator[tuple[str, DeviceBase]]:
        yield from self._devices.items()

    @property
    def has_qhub(self) -> bool:
        return self._ds.has_qhub

    @asynccontextmanager
    async def capture_logs(self):
        async with self._data_servers.capture_logs():
            yield

    def set_timeout(self, timeout_s: float | None):
        self._timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s

    def find_by_uid(self, device_uid) -> DeviceBase:
        device = self._devices.get(device_uid)
        if device is None:
            raise LabOneQControllerException(
                f"Could not find device object for the device uid '{device_uid}'"
            )
        return device

    def find_by_node_path(self, path: str) -> DeviceBase:
        if m := re.match(r"^/?(dev[^/]+)/.+", path.lower()):
            serial = m.group(1)
            for _, dev in self.all:
                if dev.serial == serial:
                    return dev
        raise LabOneQControllerException(f"Could not find device for the path '{path}'")

    async def connect(
        self,
        do_emulation: bool,
        reset_devices: bool = False,
        disable_runtime_checks: bool = False,
    ):
        await self._prepare_data_servers(do_emulation=do_emulation)
        await for_each(self._prepare_devices(), DeviceBase.disconnect)
        await self.for_each(
            DeviceBase.connect,
            emulator_state=self.emulator_state if do_emulation else None,
            disable_runtime_checks=disable_runtime_checks,
            timeout_s=self._timeout_s,
        )
        async with self.capture_logs():
            await self.configure_device_setup(reset_devices=reset_devices)

    async def _configure_async(
        self,
        devices: list[DeviceBase],
        control_nodes_getter: Callable[[DeviceBase], list[NodeControlBase]],
        config_name: str,
    ):
        await _gather(
            *(
                device.exec_config_step(
                    control_nodes=control_nodes_getter(device),
                    config_name=config_name,
                    timeout_s=self._timeout_s,
                )
                for device in devices
            )
        )

    async def configure_device_setup(self, reset_devices: bool):
        _logger.info("Configuring the device setup")

        def _followers_of(parents: list[DeviceBase]) -> list[DeviceBase]:
            children = []
            for parent_dev in parents:
                for dev_ref in parent_dev._downlinks:
                    dev = dev_ref()
                    if dev is not None:
                        children.append(dev)
            return children

        if reset_devices:
            await self._configure_async(
                [device for _, device in self.all if not device.is_secondary],
                lambda d: d.load_factory_preset_control_nodes(),
                "Reset to factory defaults",
            )
            # TODO(2K): Error check
            for _, device in self.all:
                device.clear_cache()

        configs = {
            "Configure runtime checks": lambda d: d.runtime_check_control_nodes(),
            "Reference clock switching": lambda d: d.clock_source_control_nodes(),
            "System frequency switching": lambda d: d.system_freq_control_nodes(),
            "Setting RF channel offsets": lambda d: d.rf_offset_control_nodes(),
        }

        leaders = [
            dev
            for dev in self._devices.values()
            if dev.is_leader() or dev.is_standalone()
        ]
        for config_name, control_nodes_getter in configs.items():
            # Begin by applying a config step from the leader(s), and then proceed with
            # the downstream devices. This is because downstream devices may rely on the
            # settings of upstream devices, such as an external reference supply. If there
            # are any dependencies in the reverse direction, such as the status of a ZSync
            # link, they should be resolved by moving the dependent settings to a later
            # configuration step.
            targets = leaders
            while len(targets) > 0:
                await self._configure_async(targets, control_nodes_getter, config_name)
                targets = _followers_of(targets)

        # Check if the ZSync link is established with port autodetection
        await self.for_each(DeviceBase.wait_for_zsync_link, timeout_s=self._timeout_s)

        _logger.info("The device setup is configured")

    async def disconnect(self):
        await self.for_each(DeviceBase.disconnect)
        self._devices = {}
        self._data_servers.close()
        self._data_servers = DataServerConnections()
        self._emulator_state = None

    async def disable_outputs(
        self,
        device_uids: list[str] | None = None,
        logical_signals: list[str] | None = None,
        unused_only: bool = False,
    ):
        # Set of outputs to disable or skip (depending on the 'invert' param) per device.
        # Rationale for the logic: the actual number of outputs is only known by the connected
        # device object, here we can only determine the outputs mapped in the device setup.
        outputs_per_device: dict[str, set[int]] = defaultdict(set)

        if logical_signals is None:
            invert = True
            known_device_uids = [uid for uid, _ in self.all]
            if device_uids is None:
                device_uids = known_device_uids
            else:
                device_uids = [uid for uid in device_uids if uid in known_device_uids]
            for device_uid in device_uids:
                outputs_per_device[device_uid] = (
                    self._ds.get_device_used_outputs(device_uid)
                    if unused_only
                    else set()
                )
        else:
            invert = False
            assert device_uids is None and not unused_only
            for ls_path in logical_signals:
                maybe_device_uid, outputs = self._ds.resolve_ls_path_outputs(ls_path)
                if maybe_device_uid is not None:
                    outputs_per_device[maybe_device_uid].update(outputs)

        await _gather(
            *(
                self.find_by_uid(device_uid).disable_outputs(outputs, invert)
                for device_uid, outputs in outputs_per_device.items()
            )
        )

    async def for_each(
        self,
        device_method: Callable[..., Coroutine[Any, Any, None]],
        *args,
        **kwargs,
    ):
        """Call an async method on all devices of a given class in parallel."""
        await for_each(self._devices.values(), device_method, *args, **kwargs)

    async def for_each_collect(
        self,
        device_method: Callable[..., Coroutine[Any, Any, list[str]]],
        *args,
        **kwargs,
    ) -> list[str]:
        """Call an async method on all devices of a given class in parallel.

        Returns the concatenated lists the calls return.
        """
        results = await for_each(self._devices.values(), device_method, *args, **kwargs)
        return [item for result in results for item in result]

    async def _prepare_data_servers(self, do_emulation: bool):
        """Connect to the data servers of the device setup.

        Closes the connections it replaces. If connecting fails, closes the
        connections it opened.
        """
        updated_data_servers = DataServerConnections()
        try:
            await self._connect_data_servers(updated_data_servers, do_emulation)
        except BaseException:
            updated_data_servers.close()
            raise
        self._data_servers.close()
        self._data_servers = updated_data_servers

    async def _connect_data_servers(
        self, updated_data_servers: DataServerConnections, do_emulation: bool
    ):
        for server_uid, server_qualifier in self._ds.servers:
            if server_qualifier.port == -1:  # Dummy server
                data_server_connection = None
            else:
                _logger.info(
                    "Connecting to data server at %s:%s",
                    server_qualifier.host,
                    server_qualifier.port,
                )
                data_server_connection = await DataServerConnection.connect(
                    server_qualifier=server_qualifier,
                    emulator_state=self.emulator_state if do_emulation else None,
                    timeout_s=self._timeout_s,
                    setup_caps=self._ds.setup_caps,
                )
                data_server_connection.check_dataserver_device_compatibility(
                    self._ignore_version_mismatch,
                    self._ds.server_device_serials(server_uid),
                )
            updated_data_servers.add(server_uid, data_server_connection)

    def _prepare_devices(self) -> list[DeviceBase]:
        """Create the devices of the device setup, and return those they replace."""
        updated_devices: dict[str, DeviceBase] = {}
        for device_qualifier in self._ds.devices:
            data_server = self._data_servers.get(device_qualifier.server_uid)
            server_qualifier = (
                ServerQualifier()
                if data_server is None
                else data_server.server_qualifier
            )
            setup_caps = (
                self._ds.setup_caps if data_server is None else data_server.setup_caps
            )
            updated_devices[device_qualifier.uid] = DeviceFactory.create(
                server_qualifier, device_qualifier, setup_caps
            )
        replaced = list(self._devices.values())
        self._devices = updated_devices

        # Update device links and leader/follower status
        for device_qualifier in self._ds.devices:
            from_dev = self._devices[device_qualifier.uid]
            for to_dev_uid in self._ds.downlinks_by_device_uid(device_qualifier.uid):
                to_dev = self._devices.get(to_dev_uid)
                if to_dev is None:
                    raise LabOneQControllerException(
                        f"Device '{to_dev_uid}' referenced by '{device_qualifier.uid}' was not found."
                    )
                from_dev.add_downlink(to_dev)
                to_dev.add_uplink(from_dev)

        # Move various device settings from device setup
        for device_qualifier in self._ds.devices:
            dev = self._devices[device_qualifier.uid]
            dev.update_clock_source(
                device_qualifier.options.force_internal_clock_source
            )
            dev.update_from_device_setup(self._ds)
        return replaced

    async def fetch_device_errors(self) -> str | None:
        all_errors: list[str] = []
        for _, device in self.all:
            dev_errors = await device.fetch_errors()
            all_errors.extend(decode_errors(dev_errors, device.dev_repr))
        if len(all_errors) == 0:
            return None
        all_messages = "\n".join(all_errors)
        return f"Error(s) happened on device(s) during the execution of the experiment. Error messages:\n{all_messages}"

    def reset_reported_device_errors(self):
        self._reported_error_counts.clear()

    async def fetch_new_device_errors(self) -> str | None:
        """Returns the device errors not returned by an earlier call."""
        new_errors: list[str] = []
        for uid, device in self.all:
            errors = decode_errors(await device.fetch_errors(), device.dev_repr)
            reported = self._reported_error_counts.get(uid, 0)
            new_errors.extend(errors[reported:])
            self._reported_error_counts[uid] = len(errors)
        if not new_errors:
            return None
        all_messages = "\n".join(new_errors)
        return f"Error(s) happened on device(s) during the execution of the experiment. Error messages:\n{all_messages}"


class DeviceErrorSeverity(Enum):
    info = 0
    warning = 1
    error = 2
    failure = 3


def decode_errors(errors: str | list[str], dev_repr: str) -> list[str]:
    collected_messages: list[str] = []
    if not isinstance(errors, list):
        errors = [errors]
    for val in errors:
        # the key in error["vector"] looks like a dict, but it's a string. so we have to use
        # json.loads to convert it into a dict.
        error_vector = json.loads(val)
        for message in error_vector["messages"]:
            severity = DeviceErrorSeverity(message["severity"])
            if message["code"] == "AWGRUNTIMEERROR" and message["params"][0] == 1:
                awg_core = int(message["attribs"][0])
                program_counter = int(message["params"][1])
                collected_messages.append(
                    f"{dev_repr}: Gap detected on AWG core {awg_core}, program counter {program_counter}"
                )
            if severity in [
                DeviceErrorSeverity.warning,
                DeviceErrorSeverity.error,
                DeviceErrorSeverity.failure,
            ] and (message["code"] not in SUPPRESSED_WARNINGS):
                collected_messages.append(
                    f"{dev_repr}: ({message['code']}) {message['message']}"
                )
    return collected_messages
