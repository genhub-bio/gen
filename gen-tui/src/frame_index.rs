use std::{collections::HashMap, hash::Hash};

use crate::{
    crawl::DoorDirection,
    geometry::{Point, WorldRect},
    node_renderer::CursorColumns,
};

/// Horizontal/vertical navigation direction over placed nodes: `Left`/`Right` cross to the
/// adjacent layer, `Up`/`Down` move within the current layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Left,
    Right,
    Up,
    Down,
}

/// One node the painter assigned coordinates to: its signed screen rect (the camera can
/// place nodes at negative screen coordinates) plus the layer navigation needs.
/// `layer` mirrors `LayoutNode::layer`.
#[derive(Debug, Clone)]
pub struct PlacedNode<N> {
    pub id: N,
    pub rect: WorldRect,
    pub layer: i32,
    /// The renderer's `NodeRenderer::cursor_row` for this node: the only row, counted up from
    /// the bottom of `rect`, the cursor may sit on, or `None` for any row.
    pub cursor_row: Option<u64>,
    /// Sequence columns available to the cursor within the node rectangle.
    pub cursor_columns: Option<CursorColumns>,
}

/// One wormhole door the painter placed: the edge from `boundary`, a node of the window, to
/// `target`, a node beyond it. Every such edge has a door of its own, so the pair identifies the
/// door. Doors are cursor stops like nodes are, reached the same ways; see [`Stop`].
#[derive(Debug, Clone)]
pub struct PlacedDoor<N> {
    pub boundary: N,
    pub target: N,
    pub rect: WorldRect,
    pub layer: i32,
    /// Whether `target` follows or precedes `boundary`, which tells which way leaves the window.
    pub side: DoorDirection,
}

impl<N> PlacedDoor<N> {
    /// The horizontal move that takes the cursor through the door: away from its boundary.
    pub fn exit_direction(&self) -> Direction {
        match self.side {
            DoorDirection::Successor => Direction::Right,
            DoorDirection::Predecessor => Direction::Left,
        }
    }
}

/// Something the cursor can sit on: a placed node or a door.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stop<N> {
    Node(N),
    /// A particular placement of a replicated domain node, numbered left-to-right then bottom-to-top.
    Copy(N, usize),
    /// The door from `boundary` to `target`.
    Door(N, N),
}

/// The per-frame product of a `GraphPainter::render` call: every node the painter placed,
/// including ones outside the visible area, plus a visible-hit subset restricted to the
/// clipped, clickable area. Rebuilt from scratch every render; nothing world-space survives
/// a frame past this. Indexing placed (not just painted) nodes matters: navigation from the
/// rightmost visible node, camera rebasing during a drag, and closest-node queries over empty
/// screen regions all need nodes just outside the viewport.
#[derive(Debug, Clone)]
pub struct FrameIndex<N> {
    placed: Vec<PlacedNode<N>>,
    /// Representative placement for each domain node. Replicated nodes have several entries in
    /// `placed`; the left-most one is used when only a domain identity is available.
    by_id: HashMap<N, usize>,
    copies: HashMap<N, Vec<usize>>,
    visible: Vec<usize>,
    /// Where each invisible node's edges meet. Such a node is never placed, so it can't be
    /// selected, but a camera or cursor aimed at it still needs to know where it landed.
    junctions: HashMap<N, Point<i64>>,
    /// Every door the painter placed, whether or not it is currently visible.
    doors: Vec<PlacedDoor<N>>,
}

impl<N> Default for FrameIndex<N> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<N> FrameIndex<N> {
    /// An index over no nodes at all, for an empty graph or a render that produced nothing.
    pub fn empty() -> Self {
        Self {
            placed: Vec::new(),
            by_id: HashMap::new(),
            copies: HashMap::new(),
            visible: Vec::new(),
            junctions: HashMap::new(),
            doors: Vec::new(),
        }
    }

    /// Whether any node was placed at all.
    pub fn is_empty(&self) -> bool {
        self.placed.is_empty()
    }

    /// Every door the painter placed, whether or not it is currently visible.
    pub fn doors(&self) -> &[PlacedDoor<N>] {
        &self.doors
    }
}

impl<N: Copy + Eq + Hash> FrameIndex<N> {
    /// Build a frame index from every placed node plus the clip area (in the same signed
    /// screen-coordinate space as each node's `rect`). Nodes intersecting `area` become the
    /// visible-hit subset; nodes entirely outside it stay indexed but are not returned by
    /// `hit`/`closest`.
    pub fn build(placed: Vec<PlacedNode<N>>, area: WorldRect) -> Self {
        let mut by_id: HashMap<N, usize> = HashMap::with_capacity(placed.len());
        let mut copies: HashMap<N, Vec<usize>> = HashMap::new();
        let mut visible = Vec::new();
        for (index, node) in placed.iter().enumerate() {
            by_id
                .entry(node.id)
                .and_modify(|representative| {
                    let previous = &placed[*representative].rect;
                    if (node.rect.left(), node.rect.bottom()) < (previous.left(), previous.bottom())
                    {
                        *representative = index;
                    }
                })
                .or_insert(index);
            copies.entry(node.id).or_default().push(index);
            if node.rect.intersects(&area) {
                visible.push(index);
            }
        }
        for indices in copies.values_mut() {
            indices.sort_by_key(|&index| {
                let rect = placed[index].rect;
                (rect.left(), rect.bottom())
            });
        }
        Self {
            placed,
            by_id,
            copies,
            visible,
            junctions: HashMap::new(),
            doors: Vec::new(),
        }
    }

    /// Record the placed doors, in the same screen space as the placed rects.
    pub(crate) fn with_doors(mut self, doors: Vec<PlacedDoor<N>>) -> Self {
        self.doors = doors;
        self
    }

    /// Record where each invisible node's edges meet, in the same screen space as the placed
    /// rects.
    pub(crate) fn with_junctions(mut self, junctions: HashMap<N, Point<i64>>) -> Self {
        self.junctions = junctions;
        self
    }

    /// Where an invisible node's edges meet, if it was in the painted window.
    pub(crate) fn junction_point(&self, id: N) -> Option<Point<i64>> {
        self.junctions.get(&id).copied()
    }

    /// The placed door from `boundary` to `target`, if the painted window has it.
    pub fn door(&self, boundary: N, target: N) -> Option<&PlacedDoor<N>> {
        self.doors
            .iter()
            .find(|door| door.boundary == boundary && door.target == target)
    }

    /// The door whose rect contains `pos`, as `(boundary, target)`. Like `hit`, it only
    /// considers what is on screen.
    pub fn door_hit(&self, pos: Point<i64>, area: WorldRect) -> Option<(N, N)> {
        self.doors
            .iter()
            .find(|door| door.rect.intersects(&area) && door.rect.contains(pos))
            .map(|door| (door.boundary, door.target))
    }

    /// The screen rect a stop was placed at, whether or not it is currently visible.
    pub fn stop_rect(&self, stop: Stop<N>) -> Option<WorldRect> {
        match stop {
            Stop::Node(id) => self.rect_of(id),
            Stop::Copy(id, copy) => self
                .copy_index(id, copy)
                .map(|index| self.placed[index].rect)
                .or_else(|| self.rect_of(id)),
            Stop::Door(boundary, target) => self.door(boundary, target).map(|door| door.rect),
        }
    }

    fn copy_index(&self, id: N, copy: usize) -> Option<usize> {
        self.copies.get(&id)?.get(copy).copied()
    }

    fn stop_for_placed(&self, index: usize) -> Stop<N> {
        let node = &self.placed[index];
        match self.copies.get(&node.id) {
            Some(copies) if copies.len() > 1 => Stop::Copy(
                node.id,
                copies
                    .iter()
                    .position(|&copy_index| copy_index == index)
                    .expect("should index every placed copy"),
            ),
            _ => Stop::Node(node.id),
        }
    }

    /// The screen rect a node was placed at, whether or not it is currently visible.
    pub fn rect_of(&self, id: N) -> Option<WorldRect> {
        self.by_id.get(&id).map(|&index| self.placed[index].rect)
    }

    /// The only row the cursor may sit on in a placed node, counted up from the bottom of its
    /// rect, when its renderer restricts the cursor to one row (see
    /// `NodeRenderer::cursor_row`).
    pub fn cursor_row(&self, id: N) -> Option<u64> {
        self.by_id
            .get(&id)
            .and_then(|&index| self.placed[index].cursor_row)
    }

    /// Sequence columns the renderer makes available in a placed node.
    pub fn cursor_columns(&self, id: N) -> Option<&CursorColumns> {
        self.by_id
            .get(&id)
            .and_then(|&index| self.placed[index].cursor_columns.as_ref())
    }

    /// The layer a node was placed in, whether or not it is currently visible.
    #[cfg(test)]
    pub(crate) fn layer_of(&self, id: N) -> Option<i32> {
        self.by_id.get(&id).map(|&index| self.placed[index].layer)
    }

    /// Every node the painter placed, whether or not it is currently visible.
    pub fn ids(&self) -> impl Iterator<Item = N> + '_ {
        self.placed.iter().map(|node| node.id)
    }

    /// Every node the painter placed that intersected the render area on the last frame - the
    /// same subset used by `hit`/`closest`. Lets a second view over the same frame mirror
    /// which nodes are on screen in this one.
    pub fn visible_ids(&self) -> impl Iterator<Item = N> + '_ {
        self.visible.iter().map(|&index| self.placed[index].id)
    }

    /// The node whose visible rect contains `pos`, plus the fractional offset (0.0-1.0 on
    /// each axis, relative to the rect's bottom-left) of `pos` within that rect. Only
    /// considers the visible subset, matching click-to-select semantics.
    pub fn hit(&self, pos: Point<i64>) -> Option<(N, (f64, f64))> {
        self.hit_stop(pos).map(|(stop, fractional)| {
            let node = match stop {
                Stop::Node(node) | Stop::Copy(node, _) => node,
                Stop::Door(..) => unreachable!("node hits never include doors"),
            };
            (node, fractional)
        })
    }

    /// The particular visible copy at `pos`, preserving its placement for cursor navigation.
    pub fn hit_stop(&self, pos: Point<i64>) -> Option<(Stop<N>, (f64, f64))> {
        self.visible.iter().find_map(|&index| {
            let node = &self.placed[index];
            if !node.rect.contains(pos) {
                return None;
            }
            let stop = self.stop_for_placed(index);
            Some((stop, node.rect.fraction_of(pos)))
        })
    }

    /// The visible node whose rect is closest to `pos` (nearest-cell distance). Used for
    /// free-pan camera rebasing onto whatever is currently on screen.
    pub fn closest(&self, pos: Point<i64>) -> Option<N> {
        self.visible
            .iter()
            .min_by_key(|&&index| {
                let rect = self.placed[index].rect;
                let closest_cell = rect.find_closest_cell(pos);
                let dx = closest_cell.x - pos.x;
                let dy = closest_cell.y - pos.y;
                dx * dx + dy * dy
            })
            .map(|&index| self.placed[index].id)
    }

    /// The placed node closest to `pos` among those lying `toward` it (`Left` or `Right` of
    /// `pos`), or among every placed node when `toward` is `None` or nothing lies that way.
    /// Moves the cursor off a junction onto whichever of the junction's branches is nearest,
    /// however many there are.
    pub(crate) fn closest_toward(&self, pos: Point<i64>, toward: Option<Direction>) -> Option<N> {
        let distance = |node: &PlacedNode<N>| {
            let closest_cell = node.rect.find_closest_cell(pos);
            let dx = closest_cell.x - pos.x;
            let dy = closest_cell.y - pos.y;
            dx * dx + dy * dy
        };
        let lies_toward = |node: &&PlacedNode<N>| match toward {
            Some(Direction::Right) => node.rect.center().x > pos.x,
            Some(Direction::Left) => node.rect.center().x < pos.x,
            Some(Direction::Up | Direction::Down) | None => true,
        };
        self.placed
            .iter()
            .filter(lies_toward)
            .min_by_key(|node| distance(node))
            .or_else(|| self.placed.iter().min_by_key(|node| distance(node)))
            .map(|node| node.id)
    }

    /// The stop next to `from` in `direction`, considering every placed node and door the way
    /// `neighbor` considers nodes: `Left`/`Right` pick the nearest stop in the nearest adjacent
    /// layer, `Up`/`Down` the nearest in the same layer. A stop is never its own neighbor.
    pub fn neighbor_stop(&self, from: Stop<N>, direction: Direction) -> Option<Stop<N>> {
        let (origin_rect, origin_layer) = match from {
            Stop::Node(id) => {
                let node = &self.placed[*self.by_id.get(&id)?];
                (node.rect, node.layer)
            }
            Stop::Copy(id, copy) => {
                let index = self
                    .copy_index(id, copy)
                    .or_else(|| self.by_id.get(&id).copied())?;
                let node = &self.placed[index];
                (node.rect, node.layer)
            }
            Stop::Door(boundary, target) => {
                let door = self.door(boundary, target)?;
                (door.rect, door.layer)
            }
        };
        let stops = self
            .placed
            .iter()
            .enumerate()
            .map(|(index, node)| (self.stop_for_placed(index), node.rect, node.layer))
            .chain(self.doors.iter().map(|door| {
                (
                    Stop::Door(door.boundary, door.target),
                    door.rect,
                    door.layer,
                )
            }))
            .filter(|(stop, _, _)| match (from, stop) {
                (
                    Stop::Node(from_id) | Stop::Copy(from_id, _),
                    Stop::Node(id) | Stop::Copy(id, _),
                ) => from_id != *id,
                _ => *stop != from,
            });
        let origin_y = origin_rect.center().y;
        match direction {
            Direction::Left | Direction::Right => stops
                .filter(|(_, _, layer)| {
                    if direction == Direction::Right {
                        *layer > origin_layer
                    } else {
                        *layer < origin_layer
                    }
                })
                .min_by_key(|(_, rect, layer)| {
                    (
                        (layer - origin_layer).abs(),
                        (rect.center().y - origin_y).abs(),
                    )
                }),
            Direction::Up | Direction::Down => stops
                .filter(|(_, rect, layer)| {
                    *layer == origin_layer
                        && if direction == Direction::Up {
                            rect.center().y > origin_y
                        } else {
                            rect.center().y < origin_y
                        }
                })
                .min_by_key(|(_, rect, _)| (rect.center().y - origin_y).abs()),
        }
        .map(|(stop, _, _)| stop)
    }

    /// The neighboring placed node in `direction`, considering every placed node (not just
    /// the visible subset) so navigation can reach nodes just outside the viewport.
    /// `Left`/`Right` pick the nearest node in the nearest adjacent layer in that direction;
    /// `Up`/`Down` pick the nearest node within the same layer.
    pub fn neighbor(&self, id: N, direction: Direction) -> Option<N> {
        let index = *self.by_id.get(&id)?;
        let origin = &self.placed[index];

        match direction {
            Direction::Left | Direction::Right => {
                let mut candidates: Vec<&PlacedNode<N>> = self
                    .placed
                    .iter()
                    .filter(|node| {
                        if direction == Direction::Right {
                            node.layer > origin.layer
                        } else {
                            node.layer < origin.layer
                        }
                    })
                    .collect();
                candidates.sort_by_key(|node| {
                    let layer_distance = (node.layer - origin.layer).abs();
                    let cross_distance = (node.rect.center().y - origin.rect.center().y).abs();
                    (layer_distance, cross_distance)
                });
                candidates.first().map(|node| node.id)
            }
            Direction::Up | Direction::Down => {
                let mut candidates: Vec<&PlacedNode<N>> = self
                    .placed
                    .iter()
                    .filter(|node| {
                        node.layer == origin.layer
                            && if direction == Direction::Up {
                                node.rect.center().y > origin.rect.center().y
                            } else {
                                node.rect.center().y < origin.rect.center().y
                            }
                    })
                    .collect();
                candidates
                    .sort_by_key(|node| (node.rect.center().y - origin.rect.center().y).abs());
                candidates.first().map(|node| node.id)
            }
        }
    }

    /// The neighboring node placement, retaining the chosen copy while skipping doors.
    pub fn neighbor_node_stop(&self, from: Stop<N>, direction: Direction) -> Option<Stop<N>> {
        let origin = self.stop_rect(from)?;
        let origin_layer = match from {
            Stop::Node(id) => self.placed[*self.by_id.get(&id)?].layer,
            Stop::Copy(id, copy) => self.placed[self.copy_index(id, copy)?].layer,
            Stop::Door(..) => return None,
        };
        let from_id = match from {
            Stop::Node(id) | Stop::Copy(id, _) => id,
            Stop::Door(..) => return None,
        };
        self.placed
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                node.id != from_id
                    && match direction {
                        Direction::Left => node.layer < origin_layer,
                        Direction::Right => node.layer > origin_layer,
                        Direction::Up => {
                            node.layer == origin_layer && node.rect.center().y > origin.center().y
                        }
                        Direction::Down => {
                            node.layer == origin_layer && node.rect.center().y < origin.center().y
                        }
                    }
            })
            .min_by_key(|(_, node)| {
                (
                    (node.layer - origin_layer).abs(),
                    (node.rect.center().y - origin.center().y).abs(),
                )
            })
            .map(|(index, _)| self.stop_for_placed(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::WorldPos;

    fn placed(id: u32, rect: WorldRect, layer: i32) -> PlacedNode<u32> {
        PlacedNode {
            id,
            rect,
            layer,
            cursor_row: None,
            cursor_columns: None,
        }
    }

    fn small_layout() -> Vec<PlacedNode<u32>> {
        vec![
            placed(0, WorldRect::from_coords(0, 0, 2, 2), 0),
            placed(1, WorldRect::from_coords(10, 0, 12, 2), 1),
            placed(2, WorldRect::from_coords(10, 10, 12, 12), 1),
            // Placed but off the (0,0)-(20,20) clip area used below.
            placed(3, WorldRect::from_coords(30, 0, 32, 2), 2),
        ]
    }

    #[test]
    fn test_rect_of_and_visibility() {
        let area = WorldRect::from_coords(0, 0, 20, 20);
        let index = FrameIndex::build(small_layout(), area);

        assert_eq!(index.rect_of(0), Some(WorldRect::from_coords(0, 0, 2, 2)));
        // Node 3 is placed but outside the clip area, so it is not hit-testable...
        assert_eq!(index.hit(WorldPos::new(31, 1)), None);
        // ...yet its rect is still indexed (offscreen navigation still needs it).
        assert_eq!(index.rect_of(3), Some(WorldRect::from_coords(30, 0, 32, 2)));
    }

    #[test]
    fn test_visible_ids_matches_hit_testable_subset() {
        let area = WorldRect::from_coords(0, 0, 20, 20);
        let index = FrameIndex::build(small_layout(), area);

        let mut visible: Vec<u32> = index.visible_ids().collect();
        visible.sort_unstable();
        // Node 3 is placed outside the clip area, so it is excluded from visible_ids just
        // like it is from hit/closest.
        assert_eq!(visible, vec![0, 1, 2]);
    }

    #[test]
    fn test_hit_returns_fractional_offset() {
        let area = WorldRect::from_coords(0, 0, 20, 20);
        let index = FrameIndex::build(small_layout(), area);

        let (id, frac) = index.hit(WorldPos::new(1, 1)).expect("should hit node 0");
        assert_eq!(id, 0);
        assert_eq!(frac, (0.5, 0.5));

        let bottom_left = index
            .hit(WorldPos::new(0, 0))
            .expect("should hit the corner");
        assert_eq!(bottom_left.1, (0.0, 0.0));
    }

    #[test]
    fn test_replicated_node_hit_keeps_its_copy() {
        let area = WorldRect::from_coords(0, 0, 30, 20);
        let index = FrameIndex::build(
            vec![
                placed(0, WorldRect::from_coords(10, 10, 12, 12), 1),
                placed(0, WorldRect::from_coords(10, 0, 12, 2), 1),
            ],
            area,
        );

        let (lower, _) = index
            .hit_stop(WorldPos::new(11, 1))
            .expect("should hit lower copy");
        let (upper, _) = index
            .hit_stop(WorldPos::new(11, 11))
            .expect("should hit upper copy");
        assert_ne!(lower, upper);
        assert_eq!(
            index.stop_rect(lower),
            Some(WorldRect::from_coords(10, 0, 12, 2))
        );
        assert_eq!(
            index.stop_rect(upper),
            Some(WorldRect::from_coords(10, 10, 12, 12))
        );
        assert_eq!(index.rect_of(0), index.stop_rect(lower));
    }

    #[test]
    fn test_closest_prefers_nearest_visible_node() {
        let area = WorldRect::from_coords(0, 0, 20, 20);
        let index = FrameIndex::build(small_layout(), area);

        // Closer to node 1 (10,0)-(12,2) than node 2 (10,10)-(12,12).
        assert_eq!(index.closest(WorldPos::new(11, 3)), Some(1));
        // Node 3 is offscreen (outside the clip area), so it is never returned by closest()
        // even though it is nominally nearer on the x-axis than nodes 1/2.
        assert_eq!(index.closest(WorldPos::new(100, 0)), Some(1));
    }

    #[test]
    fn test_neighbor_crosses_layers_and_stays_within_layer() {
        let area = WorldRect::from_coords(0, 0, 40, 40);
        let index = FrameIndex::build(small_layout(), area);

        // From node 0 (layer 0), moving right lands in layer 1: two candidates (1 and 2),
        // node 1 is closer vertically.
        assert_eq!(index.neighbor(0, Direction::Right), Some(1));
        // From node 1, moving up (same layer) reaches node 2.
        assert_eq!(index.neighbor(1, Direction::Up), Some(2));
        // From node 1, moving left has no layer-0 candidate other than node 0.
        assert_eq!(index.neighbor(1, Direction::Left), Some(0));
        // From node 0, moving up has no same-layer candidate.
        assert_eq!(index.neighbor(0, Direction::Up), None);
    }

    #[test]
    fn test_empty_index() {
        let index: FrameIndex<u32> = FrameIndex::empty();
        assert!(index.is_empty());
        assert_eq!(index.rect_of(0), None);
        assert_eq!(index.hit(WorldPos::ZERO), None);
        assert_eq!(index.closest(WorldPos::ZERO), None);
    }
}
