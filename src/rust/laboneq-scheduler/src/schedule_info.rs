// Copyright 2024 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use laboneq_dsl::hqcs::IsLiveTarget;
use laboneq_dsl::operation::MarkStaleTarget;
use laboneq_dsl::types::{
    PulseUid, SectionAlignment, SectionTimingMode, SectionUid, SignalUid, VariableUid,
};
use laboneq_units::tinysample::{TinySamples, tiny_samples};

/// The scheduling information of a node that holds children.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScheduleInfo {
    /// Grid of the node and its children.
    /// Defaults to 1.
    pub grid: TinySamples,
    /// Grid that should be used when this node is part of a compressed loop.
    /// Defaults to 1.
    pub compressed_loop_grid: TinySamples,
    /// Signals involved in this node.
    pub signals: HashSet<SignalUid>,
    /// Variable accesses by this node and its children.
    pub accesses: HashMap<CoprocessorValue, Access>,
    pub alignment_mode: SectionAlignment,
    /// Sections that should be played after this one.
    pub play_after: Vec<SectionUid>,
    // TODO: Can we get rid of this - only needed for feedback.
    pub(crate) absolute_start: TinySamples,
    /// The timing mode of the section, controlling whether rounding is allowed or rejected.
    pub section_timing_mode: SectionTimingMode,
}

impl ScheduleInfo {
    /// Merges accesses, with writes taking precedence over reads.
    pub(crate) fn merge_accesses(
        &mut self,
        accesses: impl IntoIterator<Item = (CoprocessorValue, Access)>,
    ) {
        for (value, access) in accesses {
            let entry = self.accesses.entry(value).or_insert(access);
            *entry = (*entry).max(access);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CoprocessorValue {
    Variable(VariableUid),
    Pulse(PulseUid),
}

impl From<MarkStaleTarget> for CoprocessorValue {
    fn from(target: MarkStaleTarget) -> Self {
        match target {
            MarkStaleTarget::Variable(v) => Self::Variable(v),
            MarkStaleTarget::Pulse(p) => Self::Pulse(p),
        }
    }
}

impl From<IsLiveTarget> for CoprocessorValue {
    fn from(target: IsLiveTarget) -> Self {
        match target {
            IsLiveTarget::Variable(v) => Self::Variable(v),
            IsLiveTarget::Pulse(p) => Self::Pulse(p),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Access {
    Read = 0,
    Write = 1,
}

impl Default for ScheduleInfo {
    fn default() -> Self {
        Self {
            grid: tiny_samples(1),
            compressed_loop_grid: tiny_samples(1),
            signals: HashSet::new(),
            accesses: HashMap::new(),
            alignment_mode: SectionAlignment::Left,
            play_after: Vec::new(),
            section_timing_mode: SectionTimingMode::Relaxed,
            absolute_start: tiny_samples(0),
        }
    }
}

pub(crate) struct ScheduleInfoBuilder {
    inner: ScheduleInfo,
}

impl ScheduleInfoBuilder {
    pub(crate) fn new() -> Self {
        Self {
            inner: ScheduleInfo::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn grid(mut self, grid: impl Into<TinySamples>) -> Self {
        self.inner.grid = grid.into();
        self
    }

    pub(crate) fn signals(mut self, signals: HashSet<SignalUid>) -> Self {
        self.inner.signals = signals;
        self
    }

    pub(crate) fn access(mut self, value: impl Into<CoprocessorValue>, access: Access) -> Self {
        self.inner.accesses.insert(value.into(), access);
        self
    }

    pub(crate) fn alignment_mode(mut self, alignment_mode: SectionAlignment) -> Self {
        self.inner.alignment_mode = alignment_mode;
        self
    }

    pub(crate) fn section_timing_mode(mut self, section_timing_mode: SectionTimingMode) -> Self {
        self.inner.section_timing_mode = section_timing_mode;
        self
    }

    pub(crate) fn play_after(mut self, play_after: Vec<SectionUid>) -> Self {
        self.inner.play_after = play_after;
        self
    }

    pub(crate) fn build(self) -> ScheduleInfo {
        self.inner
    }
}

impl Default for ScheduleInfoBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Copy, Eq)]
pub(crate) enum RepetitionMode {
    Fastest,
    Constant { time: TinySamples },
    Auto,
}
