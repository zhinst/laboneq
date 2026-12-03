// Copyright 2025 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use laboneq_dsl::types::ParameterUid;
use laboneq_ir::MatchTarget;

use crate::ScheduledNode;
use crate::schedule_info::ScheduleInfoBuilder;
use crate::scheduled_node::Kind;
use crate::scheduled_node::{NodeChild, Source};

/// This function modifies the scheduled tree to unroll all sweep unconditionally.
///
/// The unrolling will do the following:
///
/// - All the loops will be unrolled according to their iteration count
/// - [Kind::Match] and [Kind::Case] acting on sweep parameters will be resolved to [Kind::Section]s
pub(crate) fn unroll_loops(node: &mut ScheduledNode) {
    unroll(node, &mut Vec::new());
}

/// The iteration of an unrolled loop, per parameter of the loop.
type Iterations = Vec<(ParameterUid, usize)>;

/// Unrolls the loops in `node` and its descendants.
///
/// `enclosing` holds the iterations of the unrolled loops around `node`.
///
/// Unrolling sounds simple, but various ways in which loops and matches can be nested, make the code intricate.
/// We need to make sure that the following requirements are satisfied:
///
/// - **Cases are moved, not copied.** In an RB-like experiment each case holds a long pulse
///   sequence, and the cases are the largest part of the tree. Naively copying cases into every
///   iteration, only to drop their original copies is costly on compiler performance.
/// - **Loops are unrolled outermost first.** Otherwise an inner loop copies every case of a
///   match on an outer parameter once per inner iteration, before the outer loop selects one.
/// - **Matches are resolved in two places.** Copying an iteration resolves the matches on the
///   loop's parameters. A match left inside a moved case, such as a nested match on the same parameter,
///   is resolved later, by the walk that unrolls the inner loops. An inner loop over an outer loop's
///   parameter shadows it.
fn unroll(node: &mut ScheduledNode, enclosing: &mut Iterations) {
    if let Kind::Match {
        target: MatchTarget::SweepParameter(param),
        ..
    } = &node.kind
    {
        // Find the iteration of the matched parameter, taking the innermost loop that sweeps the parameter.
        let iteration = enclosing
            .iter()
            .rfind(|(parameter, _)| parameter == param)
            .map(|&(_, iteration)| iteration)
            .expect("parameter match not inside parameter's sweep scope");

        // Keep the case for `iteration` only
        let mut case = std::mem::replace(&mut node.children[iteration].node, dummy_node());
        node.children = Vec::with_capacity(1);
        transform_into_section(node);
        transform_into_section(&mut case);
        node.add_child(0.into(), case);
    }

    if let Kind::Loop {
        parameters,
        iterations,
        ..
    } = &node.kind
        && !parameters.is_empty()
        && node.children.len() == 1
    {
        let parameters = parameters.clone();
        let num_iterations = iterations.get() as usize;
        let mut body = node.take_children().pop().unwrap().node;
        // Unfolds `body` into `num_iterations` iterations of the loop
        node.children = (0..num_iterations)
            .map(|i| NodeChild {
                offset: 0.into(),
                node: copy_iteration(&mut body, &parameters, num_iterations, i),
            })
            .collect();

        let outer_bindings = enclosing.len();
        for (iteration, child) in node.children.iter_mut().enumerate() {
            enclosing.extend(parameters.iter().map(|&parameter| (parameter, iteration)));
            unroll(&mut child.node, enclosing);
            enclosing.truncate(outer_bindings);
        }
        return;
    }

    for child in node.children.iter_mut() {
        unroll(&mut child.node, enclosing);
    }
}

/// Copies `node` and its descendants for `iteration`.
///
/// Each match on one of `parameters` becomes a section holding its case `iteration`. The
/// case is moved out of the match, not copied, and its contents are left as they are: the
/// walk neither copies nor resolves anything inside it. Below an inner loop that sweeps
/// one of `parameters` again, the matches on that parameter are left to the inner loop.
fn copy_iteration<'a>(
    node: &mut ScheduledNode<'a>,
    parameters: &[ParameterUid],
    num_iterations: usize,
    iteration: usize,
) -> ScheduledNode<'a> {
    if is_match_on(node, parameters, num_iterations) {
        let mut case = std::mem::replace(&mut node.children[iteration].node, dummy_node());
        let mut match_ = copy_with_empty_children(node, 1);
        transform_into_section(&mut match_);
        transform_into_section(&mut case);
        match_.add_child(0.into(), case);
        return match_;
    }
    let unshadowed;
    let parameters = match unshadowed_parameters(&node.kind, parameters) {
        Some(remaining) => {
            unshadowed = remaining;
            &unshadowed
        }
        None => parameters,
    };
    let mut copy = copy_with_empty_children(node, node.children.len());
    for child in node.children.iter_mut() {
        copy.children.push(NodeChild {
            offset: child.offset,
            node: copy_iteration(&mut child.node, parameters, num_iterations, iteration),
        });
    }
    copy
}

/// Returns whether `node` is a match on one of `parameters`, which then has a case per
/// iteration of their loop.
fn is_match_on(node: &ScheduledNode, parameters: &[ParameterUid], num_iterations: usize) -> bool {
    let Kind::Match {
        target: MatchTarget::SweepParameter(param),
        ..
    } = &node.kind
    else {
        return false;
    };
    if !parameters.contains(param) {
        return false;
    }
    assert_eq!(
        node.children.len(),
        num_iterations,
        "number of cases not matching loop iterations"
    );
    true
}

/// Returns `parameters` without those that a loop of `kind` sweeps again, if it does.
///
/// A match inside such a loop selects by the iteration of the inner loop.
fn unshadowed_parameters(kind: &Kind, parameters: &[ParameterUid]) -> Option<Vec<ParameterUid>> {
    let Kind::Loop {
        parameters: swept, ..
    } = kind
    else {
        return None;
    };
    if !swept.iter().any(|param| parameters.contains(param)) {
        return None;
    }
    Some(
        parameters
            .iter()
            .filter(|param| !swept.contains(param))
            .copied()
            .collect(),
    )
}

fn copy_with_empty_children<'a>(
    node: &ScheduledNode<'a>,
    children_capacity: usize,
) -> ScheduledNode<'a> {
    ScheduledNode {
        kind: node.kind.clone(),
        source: node.source.clone(),
        length: node.length,
        schedule: node.schedule.clone(),
        children: Vec::with_capacity(children_capacity),
    }
}

/// Arbitrary node without meaning, to use as replacement when taking other nodes.
fn dummy_node() -> ScheduledNode<'static> {
    ScheduledNode::with_children(
        Kind::LoopIteration,
        Source::None,
        ScheduleInfoBuilder::new().build(),
        0,
    )
}

/// Change the node kind to `Section`
fn transform_into_section(node: &mut ScheduledNode) {
    let uid = node.kind.section_uid().expect("not a section");
    node.kind = Kind::Section {
        uid,
        has_triggers: false,
        on_system_grid: false,
    };
    node.source = Source::None;
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::scheduled_node::{Length, node_structure};

    const ROOT: Kind = Kind::Root;
    const ITERATION: Kind = Kind::LoopIteration;

    fn loop_kind(uid: u32, iterations: u32, parameters: &[u32]) -> Kind {
        Kind::Loop {
            uid: uid.into(),
            iterations: NonZeroU32::new(iterations).unwrap(),
            compressed: parameters.is_empty() && iterations > 1,
            parameters: parameters
                .iter()
                .map(|&parameter| parameter.into())
                .collect(),
            reset_oscillator_phase: false,
            repetition_mode: None,
        }
    }

    fn sweep_loop(loop_uid: u32, parameter_uid: u32, iterations: u32) -> Kind {
        loop_kind(loop_uid, iterations, &[parameter_uid])
    }

    fn section_kind(uid: u32) -> Kind {
        Kind::Section {
            uid: uid.into(),
            has_triggers: false,
            on_system_grid: false,
        }
    }

    fn match_kind(uid: u32, parameter: u32) -> Kind {
        Kind::Match {
            uid: uid.into(),
            target: MatchTarget::SweepParameter(parameter.into()),
            local: false,
        }
    }

    fn case_kind(uid: u32, state: usize) -> Kind {
        Kind::Case {
            uid: uid.into(),
            state,
        }
    }

    #[test]
    fn test_unroll_loop() {
        let loop_top = loop_kind(0, 8, &[]);
        let loop_to_unroll = sweep_loop(1, 1, 4);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                loop_top.clone(),
                [(0, loop_to_unroll.clone(), [(0, ITERATION, [])]),]
            )]
        );
        unroll_loops(&mut root);
        let root_expected = node_structure!(
            ROOT,
            [(
                0,
                loop_top,
                [(
                    0,
                    loop_to_unroll,
                    [
                        (0, ITERATION, []),
                        (0, ITERATION, []),
                        (0, ITERATION, []),
                        (0, ITERATION, [])
                    ]
                ),]
            )]
        );
        assert_eq!(root, root_expected);
        // Unroll again, should have no effect
        unroll_loops(&mut root);
        assert_eq!(root, root_expected);
    }

    /// Test that unrolling a loop containing a match on a sweep parameter works correctly.
    #[test]
    fn test_unroll_loop_parameter_match_handling() {
        let loop_to_unroll = sweep_loop(1, 1, 2);
        let match_ = match_kind(2, 1);
        let case_0 = case_kind(3, 0);
        let case_1 = case_kind(4, 1);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                loop_to_unroll.clone(),
                [(
                    0,
                    ITERATION,
                    [(0, match_, [(0, case_0, []), (0, case_1, [])])]
                ),]
            )]
        );

        unroll_loops(&mut root);

        // Expected structure after unrolling:
        // The match should be replaced by sections corresponding to the selected case
        // for each iteration of the loop.
        let root_expected = node_structure!(
            ROOT,
            [(
                0,
                loop_to_unroll.clone(),
                [
                    (
                        0,
                        ITERATION,
                        [(0, section_kind(2), [(0, section_kind(3), [])])]
                    ),
                    (
                        0,
                        ITERATION,
                        [(0, section_kind(2), [(0, section_kind(4), [])])]
                    ),
                ]
            )]
        );
        assert_eq!(root, root_expected);
    }

    /// Test that every iteration of an outer loop receives a fully unrolled copy of an inner loop.
    #[test]
    fn test_unroll_nested_loops() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 20, 3);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                outer.clone(),
                [(0, ITERATION, [(0, inner.clone(), [(0, ITERATION, [])])])]
            )]
        );

        unroll_loops(&mut root);

        let inner_unrolled = || {
            node_structure!(
                inner.clone(),
                [(0, ITERATION, []), (0, ITERATION, []), (0, ITERATION, [])]
            )
        };
        let mut outer_expected = node_structure!(outer.clone(), []);
        for _ in 0..2 {
            let mut iteration = node_structure!(ITERATION, []);
            iteration.add_child(0.into(), inner_unrolled());
            outer_expected.add_child(0.into(), iteration);
        }
        let mut root_expected = node_structure!(ROOT, []);
        root_expected.add_child(0.into(), outer_expected);
        assert_eq!(root, root_expected);
    }

    /// Test that a match on an outer sweep parameter inside an inner loop selects
    /// the same case in every inner iteration.
    #[test]
    fn test_unroll_match_on_outer_parameter_in_inner_loop() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 20, 3);
        let match_ = match_kind(3, 10);
        let case_0 = case_kind(4, 0);
        let case_1 = case_kind(5, 1);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                outer.clone(),
                [(
                    0,
                    ITERATION,
                    [(
                        0,
                        inner.clone(),
                        [(
                            0,
                            ITERATION,
                            [(
                                0,
                                match_.clone(),
                                [(0, case_0.clone(), []), (0, case_1.clone(), [])]
                            )]
                        )]
                    )]
                )]
            )]
        );

        unroll_loops(&mut root);

        let mut outer_expected = node_structure!(outer.clone(), []);
        for case_uid in [4, 5] {
            let mut inner_expected = node_structure!(inner.clone(), []);
            for _ in 0..3 {
                inner_expected.add_child(
                    0.into(),
                    node_structure!(
                        ITERATION,
                        [(0, section_kind(3), [(0, section_kind(case_uid), [])])]
                    ),
                );
            }
            let mut iteration = node_structure!(ITERATION, []);
            iteration.add_child(0.into(), inner_expected);
            outer_expected.add_child(0.into(), iteration);
        }
        let mut root_expected = node_structure!(ROOT, []);
        root_expected.add_child(0.into(), outer_expected);
        assert_eq!(root, root_expected);
    }

    /// Test that a match on an inner sweep parameter selects the case of the inner iteration
    /// in every outer iteration.
    #[test]
    fn test_unroll_match_on_inner_parameter_in_nested_loops() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 20, 2);
        let match_ = match_kind(3, 20);
        let case_0 = case_kind(4, 0);
        let case_1 = case_kind(5, 1);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                outer.clone(),
                [(
                    0,
                    ITERATION,
                    [(
                        0,
                        inner.clone(),
                        [(
                            0,
                            ITERATION,
                            [(
                                0,
                                match_.clone(),
                                [(0, case_0.clone(), []), (0, case_1.clone(), [])]
                            )]
                        )]
                    )]
                )]
            )]
        );

        unroll_loops(&mut root);

        let mut outer_expected = node_structure!(outer.clone(), []);
        for _ in 0..2 {
            let mut inner_expected = node_structure!(inner.clone(), []);
            for case_uid in [4, 5] {
                inner_expected.add_child(
                    0.into(),
                    node_structure!(
                        ITERATION,
                        [(0, section_kind(3), [(0, section_kind(case_uid), [])])]
                    ),
                );
            }
            let mut iteration = node_structure!(ITERATION, []);
            iteration.add_child(0.into(), inner_expected);
            outer_expected.add_child(0.into(), iteration);
        }
        let mut root_expected = node_structure!(ROOT, []);
        root_expected.add_child(0.into(), outer_expected);
        assert_eq!(root, root_expected);
    }

    /// Test a match is resolved to its case in the edge case of a single-iteration loop.
    #[test]
    fn test_unroll_single_iteration_loop_with_match() {
        let loop_ = sweep_loop(1, 10, 1);
        let match_ = match_kind(2, 10);
        let case = case_kind(3, 0);
        let mut root = node_structure!(
            ROOT,
            [(
                0,
                loop_.clone(),
                [(0, ITERATION, [(0, match_.clone(), [(0, case.clone(), [])])])]
            )]
        );

        unroll_loops(&mut root);

        let root_expected = node_structure!(
            ROOT,
            [(
                0,
                loop_,
                [(
                    0,
                    ITERATION,
                    [(0, section_kind(2), [(0, section_kind(3), [])])]
                )]
            )]
        );
        assert_eq!(root, root_expected);
    }

    fn delay(id: u32) -> ScheduledNode<'static> {
        ScheduledNode::childless(
            Kind::Delay { signal: id.into() },
            Source::None,
            Length::Unknown,
        )
    }

    fn node(kind: Kind, children: Vec<ScheduledNode<'static>>) -> ScheduledNode<'static> {
        let mut node = ScheduledNode::with_children(
            kind,
            Source::None,
            ScheduleInfoBuilder::new().build(),
            children.len(),
        );
        for child in children {
            node.add_child(0.into(), child);
        }
        node
    }

    fn section(uid: u32, children: Vec<ScheduledNode<'static>>) -> ScheduledNode<'static> {
        node(section_kind(uid), children)
    }

    /// A match `uid` on `parameter`, whose case `i` has uid `uid + 1 + i`.
    fn match_on(
        uid: u32,
        parameter: u32,
        cases: Vec<Vec<ScheduledNode<'static>>>,
    ) -> ScheduledNode<'static> {
        let cases = cases
            .into_iter()
            .enumerate()
            .map(|(state, children)| node(case_kind(uid + 1 + state as u32, state), children))
            .collect();
        node(match_kind(uid, parameter), cases)
    }

    /// What unrolling makes of case `state` of the match `uid` built by [`match_on`].
    fn resolved(
        uid: u32,
        state: u32,
        children: Vec<ScheduledNode<'static>>,
    ) -> ScheduledNode<'static> {
        section(uid, vec![section(uid + 1 + state, children)])
    }

    fn loop_over(loop_: &Kind, body: Vec<ScheduledNode<'static>>) -> ScheduledNode<'static> {
        unrolled(loop_, vec![body])
    }

    fn unrolled(
        loop_: &Kind,
        iterations: Vec<Vec<ScheduledNode<'static>>>,
    ) -> ScheduledNode<'static> {
        let iterations = iterations
            .into_iter()
            .map(|body| node(ITERATION, body))
            .collect();
        node(loop_.clone(), iterations)
    }

    /// Test that a match on an outer sweep parameter around an inner loop selects its case
    /// before the inner loop is unrolled.
    #[test]
    fn test_unroll_match_on_outer_parameter_around_inner_loop() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 20, 2);
        let case = |i| vec![loop_over(&inner, vec![delay(i)])];
        let mut root = loop_over(&outer, vec![match_on(3, 10, vec![case(0), case(1)])]);

        let iteration = |i| {
            vec![resolved(
                3,
                i,
                vec![unrolled(&inner, vec![vec![delay(i)], vec![delay(i)]])],
            )]
        };
        unroll_loops(&mut root);
        assert_eq!(root, unrolled(&outer, vec![iteration(0), iteration(1)]));
    }

    /// Test that a match on an inner sweep parameter inside a case of a match on an outer
    /// sweep parameter selects the case of both iterations.
    #[test]
    fn test_unroll_match_on_inner_parameter_in_case_of_outer_match() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 20, 2);
        let inner_match =
            |i: u32| match_on(4, 20, vec![vec![delay(10 * i)], vec![delay(10 * i + 1)]]);
        let outer_match = match_on(7, 10, vec![vec![inner_match(0)], vec![inner_match(1)]]);
        let mut root = loop_over(&outer, vec![loop_over(&inner, vec![outer_match])]);

        let inner_iteration = |i, j| {
            vec![resolved(
                7,
                i,
                vec![resolved(4, j, vec![delay(10 * i + j)])],
            )]
        };
        let outer_iteration = |i| {
            vec![unrolled(
                &inner,
                vec![inner_iteration(i, 0), inner_iteration(i, 1)],
            )]
        };
        unroll_loops(&mut root);
        assert_eq!(
            root,
            unrolled(&outer, vec![outer_iteration(0), outer_iteration(1)])
        );
    }

    /// Test that a match nested in a case of a match on the same parameter selects the
    /// same case.
    #[test]
    fn test_unroll_nested_matches_on_same_parameter() {
        let loop_ = sweep_loop(1, 10, 2);
        let nested = |i: u32| match_on(4, 10, vec![vec![delay(10 * i)], vec![delay(10 * i + 1)]]);
        let mut root = loop_over(
            &loop_,
            vec![match_on(7, 10, vec![vec![nested(0)], vec![nested(1)]])],
        );

        let iteration = |i| vec![resolved(7, i, vec![resolved(4, i, vec![delay(11 * i)])])];
        unroll_loops(&mut root);
        assert_eq!(root, unrolled(&loop_, vec![iteration(0), iteration(1)]));
    }

    /// Test that a match on any parameter of a loop over several parameters selects the
    /// case of the loop's iteration.
    #[test]
    fn test_unroll_loop_over_several_parameters() {
        let loop_ = loop_kind(1, 2, &[10, 11]);
        let mut root = loop_over(
            &loop_,
            vec![
                match_on(2, 10, vec![vec![delay(0)], vec![delay(1)]]),
                match_on(5, 11, vec![vec![delay(10)], vec![delay(11)]]),
            ],
        );

        let iteration = |i| {
            vec![
                resolved(2, i, vec![delay(i)]),
                resolved(5, i, vec![delay(10 + i)]),
            ]
        };
        unroll_loops(&mut root);
        assert_eq!(root, unrolled(&loop_, vec![iteration(0), iteration(1)]));
    }

    /// Test that a match inside an inner loop over the parameter of an outer loop selects
    /// by the inner iteration.
    #[test]
    fn test_unroll_inner_loop_over_same_parameter() {
        let outer = sweep_loop(1, 10, 2);
        let inner = sweep_loop(2, 10, 2);
        let mut root = loop_over(
            &outer,
            vec![loop_over(
                &inner,
                vec![match_on(3, 10, vec![vec![delay(0)], vec![delay(1)]])],
            )],
        );

        let inner_unrolled = || {
            unrolled(
                &inner,
                vec![
                    vec![resolved(3, 0, vec![delay(0)])],
                    vec![resolved(3, 1, vec![delay(1)])],
                ],
            )
        };
        unroll_loops(&mut root);
        assert_eq!(
            root,
            unrolled(&outer, vec![vec![inner_unrolled()], vec![inner_unrolled()]])
        );
    }

    /// Test that matches on one parameter at several depths select the same case.
    #[test]
    fn test_unroll_matches_on_one_parameter_at_several_depths() {
        let loop_ = sweep_loop(1, 10, 2);
        let mut root = loop_over(
            &loop_,
            vec![
                match_on(2, 10, vec![vec![delay(0)], vec![delay(1)]]),
                section(
                    5,
                    vec![section(
                        6,
                        vec![match_on(7, 10, vec![vec![delay(10)], vec![delay(11)]])],
                    )],
                ),
            ],
        );

        let iteration = |i| {
            vec![
                resolved(2, i, vec![delay(i)]),
                section(
                    5,
                    vec![section(6, vec![resolved(7, i, vec![delay(10 + i)])])],
                ),
            ]
        };
        unroll_loops(&mut root);
        assert_eq!(root, unrolled(&loop_, vec![iteration(0), iteration(1)]));
    }
}
