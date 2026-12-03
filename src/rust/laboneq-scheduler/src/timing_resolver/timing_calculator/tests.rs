// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::convert::Infallible;

use laboneq_dsl::types::VariableUid;
use laboneq_units::duration::{Duration, Second};

use super::*;
use crate::schedule_info::ScheduleInfoBuilder;
use crate::scheduled_node::{Length, Source};

const X: CoprocessorValue = CoprocessorValue::Variable(VariableUid(0));
const Y: CoprocessorValue = CoprocessorValue::Variable(VariableUid(1));

#[test]
fn left_aligned_read_waits_for_preceding_write() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [access(100, X, Access::Write), access(10, X, Access::Read)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn left_aligned_write_waits_for_all_preceding_reads() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [
            access(100, X, Access::Read),
            access(10, X, Access::Read),
            access(10, X, Access::Write),
        ],
    );

    assert_eq!(offsets, [0, 0, 100].map(tiny_samples));
}

#[test]
fn accesses_to_different_values_can_overlap() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [access(100, X, Access::Write), access(10, Y, Access::Read)],
    );

    assert_eq!(offsets, [0, 0].map(tiny_samples));
}

#[test]
fn right_aligned_write_finishes_before_all_following_reads() {
    let offsets = arrange_children(
        SectionAlignment::Right,
        [
            access(10, X, Access::Write),
            access(100, X, Access::Read),
            access(10, X, Access::Read),
        ],
    );

    assert_eq!(offsets, [0, 10, 100].map(tiny_samples));
}

#[test]
fn right_aligned_read_finishes_before_following_write() {
    let offsets = arrange_children(
        SectionAlignment::Right,
        [access(100, X, Access::Read), access(10, X, Access::Write)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn left_aligned_write_waits_for_preceding_write() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [access(100, X, Access::Write), access(10, X, Access::Write)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn right_aligned_write_finishes_before_following_write() {
    let offsets = arrange_children(
        SectionAlignment::Right,
        [access(100, X, Access::Write), access(10, X, Access::Write)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn left_aligned_operations_on_the_same_signal_run_in_order() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [operation(100, 0), operation(10, 0)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn left_aligned_operations_on_different_signals_can_overlap() {
    let offsets = arrange_children(
        SectionAlignment::Left,
        [operation(100, 0), operation(10, 1)],
    );

    assert_eq!(offsets, [0, 0].map(tiny_samples));
}

#[test]
fn right_aligned_operations_on_the_same_signal_run_in_order() {
    let offsets = arrange_children(
        SectionAlignment::Right,
        [operation(100, 0), operation(10, 0)],
    );

    assert_eq!(offsets, [0, 100].map(tiny_samples));
}

#[test]
fn right_aligned_operations_on_different_signals_can_overlap() {
    let offsets = arrange_children(
        SectionAlignment::Right,
        [operation(100, 0), operation(10, 1)],
    );

    assert_eq!(offsets, [0, 90].map(tiny_samples));
}

#[test]
fn left_aligned_nested_sections_respect_shared_signals() {
    let nested = section(
        SectionAlignment::Right,
        [operation(100, 0), operation(10, 0)],
    );
    let mut outer = section(
        SectionAlignment::Left,
        [operation(20, 0), nested, operation(30, 0)],
    );

    calculate_timing(&mut outer, &grids(), None::<&NoFeedback>).unwrap();

    assert_eq!(outer.length(), tiny_samples(160));
    assert_eq!(outer.children[1].offset, tiny_samples(20));
    assert_eq!(outer.children[2].offset, tiny_samples(130));
    let nested = &outer.children[1].node;
    assert_eq!(nested.length(), tiny_samples(110));
    assert_eq!(nested.children[0].offset, tiny_samples(0));
    assert_eq!(nested.children[1].offset, tiny_samples(100));
}

#[test]
fn right_aligned_nested_sections_respect_shared_signals() {
    let nested = section(
        SectionAlignment::Left,
        [operation(100, 0), operation(10, 0)],
    );
    let mut outer = section(
        SectionAlignment::Right,
        [operation(20, 0), nested, operation(30, 0)],
    );

    calculate_timing(&mut outer, &grids(), None::<&NoFeedback>).unwrap();

    assert_eq!(outer.length(), tiny_samples(160));
    assert_eq!(outer.children[1].offset, tiny_samples(20));
    assert_eq!(outer.children[2].offset, tiny_samples(130));
    let nested = &outer.children[1].node;
    assert_eq!(nested.length(), tiny_samples(110));
    assert_eq!(nested.children[0].offset, tiny_samples(0));
    assert_eq!(nested.children[1].offset, tiny_samples(100));
}

fn section(
    alignment: SectionAlignment,
    children: impl IntoIterator<Item = ScheduledNode<'static>>,
) -> ScheduledNode<'static> {
    let schedule = ScheduleInfoBuilder::new().alignment_mode(alignment).build();
    let mut section = ScheduledNode::with_children(Kind::LoopIteration, Source::None, schedule, 0);
    for child in children {
        section.schedule_mut().signals.extend(child.signals());
        section.schedule_mut().merge_accesses(child.accesses());
        section.add_child(tiny_samples(0), child);
    }
    section
}

#[test]
fn left_aligned_nested_sections_respect_variable_accesses() {
    let nested = section(
        SectionAlignment::Right,
        [access(100, X, Access::Write), access(10, X, Access::Read)],
    );
    let mut outer = section(
        SectionAlignment::Left,
        [
            access(20, X, Access::Read),
            nested,
            access(30, X, Access::Read),
        ],
    );

    calculate_timing(&mut outer, &grids(), None::<&NoFeedback>).unwrap();

    assert_eq!(outer.length(), tiny_samples(160));
    assert_eq!(outer.children[1].offset, tiny_samples(20));
    assert_eq!(outer.children[2].offset, tiny_samples(130));
    let nested = &outer.children[1].node;
    assert_eq!(nested.length(), tiny_samples(110));
    assert_eq!(nested.children[0].offset, tiny_samples(0));
    assert_eq!(nested.children[1].offset, tiny_samples(100));
}

#[test]
fn right_aligned_nested_sections_respect_variable_accesses() {
    let nested = section(
        SectionAlignment::Left,
        [access(100, X, Access::Write), access(10, X, Access::Read)],
    );
    let mut outer = section(
        SectionAlignment::Right,
        [
            access(20, X, Access::Read),
            nested,
            access(30, X, Access::Read),
        ],
    );

    calculate_timing(&mut outer, &grids(), None::<&NoFeedback>).unwrap();

    assert_eq!(outer.length(), tiny_samples(160));
    assert_eq!(outer.children[1].offset, tiny_samples(20));
    assert_eq!(outer.children[2].offset, tiny_samples(130));
    let nested = &outer.children[1].node;
    assert_eq!(nested.length(), tiny_samples(110));
    assert_eq!(nested.children[0].offset, tiny_samples(0));
    assert_eq!(nested.children[1].offset, tiny_samples(100));
}

/// Return child start offsets for a section with the given alignment.
fn arrange_children<const N: usize>(
    alignment: SectionAlignment,
    children: [ScheduledNode<'static>; N],
) -> [TinySamples; N] {
    let schedule = ScheduleInfoBuilder::new().alignment_mode(alignment).build();
    let mut section = ScheduledNode::with_children(Kind::LoopIteration, Source::None, schedule, N);
    for child in children {
        section.add_child(tiny_samples(0), child);
    }

    calculate_timing(&mut section, &grids(), None::<&NoFeedback>).unwrap();

    std::array::from_fn(|i| section.children[i].offset)
}

/// Returns the grids of the signals of [`operation`], each 1 tinysample.
fn grids() -> SignalGrids {
    SignalGrids::from_sample_grids((0..4).map(|i| (i.into(), tiny_samples(1))))
}

/// Create an operation on `signal` with a duration in tiny samples.
fn operation(length: i64, signal: u32) -> ScheduledNode<'static> {
    let kind = Kind::Delay {
        signal: signal.into(),
    };
    ScheduledNode::childless(kind, Source::None, Length::Known(tiny_samples(length)))
}

/// Create an operation that accesses `value`, with a duration in tiny samples.
fn access(length: i64, value: CoprocessorValue, access: Access) -> ScheduledNode<'static> {
    let kind = match access {
        Access::Write => Kind::MarkStale { target: value },
        Access::Read => Kind::Expect { value },
    };
    ScheduledNode::childless(kind, Source::None, Length::Known(tiny_samples(length)))
}

struct NoFeedback;

impl FeedbackCalculator for NoFeedback {
    type Error = Infallible;

    fn compute_feedback_latency(
        &self,
        _: Duration<Second>,
        _: Duration<Second>,
        _: bool,
        _: SignalUid,
        _: &[SignalUid],
    ) -> std::result::Result<Duration<Second>, Infallible> {
        unreachable!("feedback latency is unused because these tests contain no acquisitions")
    }
}
