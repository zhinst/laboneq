// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use laboneq_common::device_traits::DeviceTraits;
use laboneq_common::types::{AwgKey, PhysicalDeviceUid, SignalKind};
use laboneq_dsl::{
    signal_calibration::{MixerCalibration, OutputRoute, PortMode, Precompensation},
    types::{AmplifierPump, DeviceUid, Oscillator, Quantity, SignalUid, ValueOrParameter},
};
use laboneq_units::duration::{Duration, Second};

#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    // Identification parameters
    pub uid: SignalUid,
    pub awg_key: AwgKey,
    pub device_uid: DeviceUid,
    /// Physical device the signal's device maps to.
    /// This UID is used to group virtual devices that share the same
    /// physical hardware, enabling proper device detection.
    pub physical_device_uid: PhysicalDeviceUid,
    /// Capabilities of the hardware the signal plays on.
    pub traits: &'static DeviceTraits,

    // Configuration parameters
    pub sampling_rate: f64,
    pub port_mode: Option<PortMode>,
    pub kind: SignalKind,

    // Calibration parameters
    pub amplitude: Option<ValueOrParameter<f64>>,
    pub oscillator: Option<Oscillator>,
    pub lo_frequency: Option<ValueOrParameter<f64>>,
    pub voltage_offset: Option<ValueOrParameter<f64>>,
    pub amplifier_pump: Option<AmplifierPump>,
    pub automute: bool,
    pub range: Option<Quantity>,
    pub precompensation: Option<Precompensation>,
    pub added_outputs: Vec<OutputRoute>,
    pub thresholds: Vec<f64>,
    pub mixer_calibration: Option<MixerCalibration>,

    // Timing parameters
    pub port_delay: Option<ValueOrParameter<Duration<Second>>>,
    pub start_delay: Duration<Second>,
    /// The part of the alignment delay too fine for the sequencer grid.
    pub signal_alignment_delay: Duration<Second>,
    pub signal_delay: Duration<Second>,
    pub oscillator_times: OscillatorTimes,
}

/// Time the schedule reserves for the hardware oscillator commands of a signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OscillatorTimes {
    /// Time reserved for a frequency switch.
    pub set_latency: Duration<Second>,
    /// Time reserved for a phase reset.
    pub reset_duration: Duration<Second>,
}

pub mod builder {
    use super::*;

    pub struct SignalBuilder {
        inner: Signal,
    }

    impl SignalBuilder {
        pub fn new(
            uid: SignalUid,
            sampling_rate: f64,
            awg_key: AwgKey,
            device_uid: DeviceUid,
            physical_device_uid: PhysicalDeviceUid,
            traits: &'static DeviceTraits,
            kind: SignalKind,
        ) -> Self {
            Self {
                inner: Signal {
                    uid,
                    sampling_rate,
                    awg_key,
                    device_uid,
                    physical_device_uid,
                    traits,
                    oscillator: None,
                    lo_frequency: None,
                    voltage_offset: None,
                    kind,
                    amplifier_pump: None,
                    port_mode: None,
                    automute: false,
                    amplitude: None,
                    signal_delay: 0.0.into(),
                    port_delay: None,
                    start_delay: 0.0.into(),
                    signal_alignment_delay: 0.0.into(),
                    oscillator_times: OscillatorTimes {
                        set_latency: 0.0.into(),
                        reset_duration: 0.0.into(),
                    },
                    range: None,
                    precompensation: None,
                    added_outputs: vec![],
                    thresholds: vec![],
                    mixer_calibration: None,
                },
            }
        }

        pub fn oscillator(mut self, oscillator: Oscillator) -> Self {
            self.inner.oscillator = Some(oscillator);
            self
        }

        pub fn lo_frequency(mut self, lo_frequency: ValueOrParameter<f64>) -> Self {
            self.inner.lo_frequency = Some(lo_frequency);
            self
        }

        pub fn voltage_offset(mut self, voltage_offset: ValueOrParameter<f64>) -> Self {
            self.inner.voltage_offset = Some(voltage_offset);
            self
        }

        pub fn amplifier_pump(mut self, amplifier_pump: AmplifierPump) -> Self {
            self.inner.amplifier_pump = Some(amplifier_pump);
            self
        }

        pub fn signal_delay(mut self, signal_delay: f64) -> Self {
            self.inner.signal_delay = signal_delay.into();
            self
        }

        pub fn port_delay(mut self, port_delay: ValueOrParameter<Duration<Second>>) -> Self {
            self.inner.port_delay = Some(port_delay);
            self
        }

        pub fn start_delay(mut self, start_delay: f64) -> Self {
            self.inner.start_delay = start_delay.into();
            self
        }

        pub fn range(mut self, range: Quantity) -> Self {
            self.inner.range = Some(range);
            self
        }

        pub fn precompensation(mut self, precompensation: Precompensation) -> Self {
            self.inner.precompensation = Some(precompensation);
            self
        }

        pub fn add_output(mut self, output_route: OutputRoute) -> Self {
            self.inner.added_outputs.push(output_route);
            self
        }

        pub fn amplitude(mut self, amplitude: ValueOrParameter<f64>) -> Self {
            self.inner.amplitude = Some(amplitude);
            self
        }

        pub fn automute(mut self, automute: bool) -> Self {
            self.inner.automute = automute;
            self
        }

        pub fn port_mode(mut self, port_mode: PortMode) -> Self {
            self.inner.port_mode = Some(port_mode);
            self
        }

        pub fn build(self) -> Signal {
            self.inner
        }
    }
}
