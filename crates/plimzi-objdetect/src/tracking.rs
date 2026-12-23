//! Frame-to-frame association for class-labeled boxes.
use crate::Detection;
use plimzi_core::ImageError;

const LIMIT: usize = 256;

struct Track {
    id: u64,
    last: Detection,
    velocity: [f64; 2],
    missed: u32,
}

fn center(b: Detection) -> [f64; 2] {
    let [x, y, r, b] = b.bounds.map(f64::from);
    [x.midpoint(r), y.midpoint(b)]
}

impl Track {
    fn predict(&self) -> Detection {
        let mut prediction = self.last;
        for (i, x) in prediction.bounds.iter_mut().enumerate() {
            *x = (f64::from(*x) + self.velocity[i % 2] * (f64::from(self.missed) + 1.)) as f32;
        }
        prediction
    }

    fn observe(&mut self, detection: Detection) {
        let a = center(self.last);
        let b = center(detection);
        self.velocity = std::array::from_fn(|i| (b[i] - a[i]) / (f64::from(self.missed) + 1.));
        self.last = detection;
        self.missed = 0;
    }
}

/// Predict each center at constant velocity and maximize the total
/// intersection over union across all compatible detections (Hungarian
/// assignment). No appearance model or long-term re-identification.
pub struct MultiTracker {
    min_iou: f64,
    max_missed: u32,
    next_id: u64,
    tracks: Vec<Track>,
}

impl MultiTracker {
    /// Require a positive overlap threshold up to 1. A track survives up to
    /// `max_missed` consecutive empty observations, subject to the track cap.
    pub fn new(min_iou: f64, max_missed: u32) -> Result<Self, ImageError> {
        if !(min_iou > 0. && min_iou <= 1.) {
            return Err(ImageError::InvalidParameter);
        }
        Ok(Self {
            min_iou,
            max_missed,
            next_id: 1,
            tracks: Vec::new(),
        })
    }

    /// Call once per equally spaced frame, including empty frames. Returns
    /// one positive ID per detection in input order. Different classes never
    /// match. Up to 256 live tracks and 256 observations per frame. Evict
    /// the longest absent tracks first when full. Errors leave state intact.
    pub fn update(&mut self, detections: &[Detection]) -> Result<Vec<u64>, ImageError> {
        self.associate(detections, f32::NEG_INFINITY, self.min_iou)
    }

    /// Match strong detections first, then recover unmatched tracks using
    /// weaker detections. Filter background noise before calling this method.
    /// Weak boxes never create tracks. Their returned ID is zero if unmatched.
    /// Call once per frame, including empty frames. Errors leave state intact.
    pub fn update_scored(
        &mut self,
        detections: &[Detection],
        strong: f32,
        recovery_iou: f64,
    ) -> Result<Vec<u64>, ImageError> {
        if !((0.0..=1.).contains(&strong)
            && recovery_iou > 0.
            && recovery_iou <= 1.
            && detections.iter().all(|d| (0.0..=1.).contains(&d.score)))
        {
            return Err(ImageError::InvalidParameter);
        }
        self.associate(detections, strong, recovery_iou)
    }

    fn associate(
        &mut self,
        detections: &[Detection],
        strong: f32,
        recovery_iou: f64,
    ) -> Result<Vec<u64>, ImageError> {
        if detections.len() > LIMIT || !detections.iter().all(|b| b.valid()) {
            return Err(ImageError::InvalidParameter);
        }
        let n = self.tracks.len().max(detections.len());
        let mut weights = vec![0.; n * n];
        for (i, track) in self.tracks.iter().enumerate() {
            let predicted = track.predict();
            if !predicted.valid() {
                continue;
            }
            for (j, &d) in detections.iter().enumerate() {
                if d.score >= strong && predicted.class == d.class {
                    let overlap = predicted.iou(d);
                    if overlap >= self.min_iou {
                        weights[i * n + j] = overlap;
                    }
                }
            }
        }

        let mut matches = if self.tracks.is_empty() || detections.is_empty() {
            vec![None; self.tracks.len()]
        } else {
            assign(&weights, n)
        };
        let new_count = detections.iter().filter(|d| d.score >= strong).count()
            - matches.iter().flatten().count();
        if matches.contains(&None) && detections.iter().any(|d| d.score < strong) {
            weights.fill(0.);
            for (i, track) in self.tracks.iter().enumerate() {
                if matches[i].is_some() {
                    continue;
                }
                let predicted = track.predict();
                if !predicted.valid() {
                    continue;
                }
                for (j, &d) in detections.iter().enumerate() {
                    if d.score < strong && predicted.class == d.class {
                        let overlap = predicted.iou(d);
                        if overlap >= recovery_iou {
                            weights[i * n + j] = overlap;
                        }
                    }
                }
            }
            for (slot, recovered) in matches.iter_mut().zip(assign(&weights, n)) {
                if slot.is_none() {
                    *slot = recovered;
                }
            }
        }
        self.next_id
            .checked_add(new_count as u64)
            .ok_or(ImageError::LayoutOverflow)?;
        let mut ids = vec![0; detections.len()];
        let mut next = Vec::with_capacity((self.tracks.len() + new_count).min(LIMIT));
        for (mut track, matched) in self.tracks.drain(..).zip(matches) {
            if let Some(j) = matched {
                track.observe(detections[j]);
                ids[j] = track.id;
            } else if track.missed < self.max_missed {
                track.missed += 1;
            } else {
                continue;
            }
            next.push(track);
        }
        if next.len() + new_count > LIMIT {
            next.sort_by_key(|t| t.missed);
            next.truncate(LIMIT - new_count);
        }
        for (id, &last) in ids.iter_mut().zip(detections) {
            if *id == 0 && last.score >= strong {
                *id = self.next_id;
                self.next_id += 1;
                next.push(Track {
                    id: *id,
                    last,
                    velocity: [0.; 2],
                    missed: 0,
                });
            }
        }
        self.tracks = next;
        Ok(ids)
    }
}

// Hungarian shortest augmenting paths. Cost is negative IoU. Zero-weight
// edges complete the square matrix and are discarded after assignment.
fn assign(weights: &[f64], n: usize) -> Vec<Option<usize>> {
    let mut u = vec![0.; n + 1];
    let mut v = vec![0.; n + 1];
    let mut owner = vec![0; n + 1];
    let mut previous = vec![0; n + 1];
    let mut slack = vec![0.; n + 1];
    let mut used = vec![false; n + 1];
    for row in 1..=n {
        // A track with no candidate cannot improve this assignment.
        if weights[(row - 1) * n..row * n].iter().all(|&w| w == 0.) {
            continue;
        }
        owner[0] = row;
        slack.fill(f64::INFINITY);
        used.fill(false);
        let mut col = 0;
        loop {
            used[col] = true;
            let i = owner[col];
            let (mut delta, mut best) = (f64::INFINITY, 0);
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let reduced = -weights[(i - 1) * n + j - 1] - u[i] - v[j];
                if reduced < slack[j] {
                    slack[j] = reduced;
                    previous[j] = col;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    best = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            col = best;
            if owner[col] == 0 {
                break;
            }
        }
        while col != 0 {
            owner[col] = owner[previous[col]];
            col = previous[col];
        }
    }
    let mut result = vec![None; n];
    for (j, &row) in owner[1..].iter().enumerate() {
        if row != 0 && weights[(row - 1) * n + j] > 0. {
            result[row - 1] = Some(j);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32) -> Detection {
        Detection {
            bounds: [x, 0., x + 10., 10.],
            class: 1,
            score: 1.,
        }
    }

    #[test]
    fn global_assignment_beats_greedy_and_ignores_forbidden_edges() {
        assert_eq!(assign(&[0.9, 0.8, 0.8, 0.], 2), [Some(1), Some(0)]);
        assert_eq!(assign(&[0., 0., 0., 0.7], 2), [None, Some(1)]);
    }

    #[test]
    fn weak_matches_bridge_occlusion_without_starting_tracks() {
        let weak = |x| Detection {
            score: 0.3,
            ..at(x)
        };
        let mut t = MultiTracker::new(0.5, 1).unwrap();
        assert_eq!(t.update_scored(&[weak(0.)], 0.7, 0.2).unwrap(), [0]);
        assert_eq!(t.update_scored(&[at(0.)], 0.7, 0.2).unwrap(), [1]);
        t.update_scored(&[], 0.7, 0.2).unwrap();
        assert!(t.update_scored(&[weak(4.)], 0.7, 0.).is_err());
        assert_eq!(
            t.update_scored(&[weak(4.), weak(40.)], 0.7, 0.2).unwrap(),
            [1, 0]
        );
        assert_eq!(
            t.update_scored(&[weak(6.), at(8.)], 0.7, 0.2).unwrap(),
            [0, 1]
        );
        let other = Detection {
            class: 2,
            ..weak(10.)
        };
        assert_eq!(t.update_scored(&[other], 0.7, 0.2).unwrap(), [0]);
        assert_eq!(t.update_scored(&[at(16.)], 0.7, 0.2).unwrap(), [1]);
    }

    #[test]
    fn keeps_ids_through_crossing_and_one_missing_frame() {
        let mut t = MultiTracker::new(0.2, 1).unwrap();
        assert_eq!(t.update(&[at(0.), at(20.)]).unwrap(), [1, 2]);
        assert_eq!(t.update(&[at(14.), at(6.)]).unwrap(), [2, 1]);
        assert_eq!(t.update(&[at(8.), at(12.)]).unwrap(), [2, 1]);
        assert_eq!(t.update(&[at(2.)]).unwrap(), [2]);
        assert_eq!(t.update(&[at(24.)]).unwrap(), [1]);
        t.update(&[]).unwrap();
        t.update(&[]).unwrap();
        assert_eq!(t.update(&[at(42.)]).unwrap(), [3]);
    }

    #[test]
    fn rejects_bad_frames_without_advancing_and_separates_classes() {
        assert!(MultiTracker::new(f64::NAN, 0).is_err());
        let mut t = MultiTracker::new(1., 0).unwrap();
        t.update(&[at(0.)]).unwrap();
        assert!(t.update(&[at(f32::NAN)]).is_err());
        assert!(t.update(&[at(0.); LIMIT + 1]).is_err());
        assert_eq!(
            t.update(&[at(0.), Detection { class: 2, ..at(0.) }])
                .unwrap(),
            [1, 2]
        );
        assert_eq!(t.update(&[Detection { class: 2, ..at(0.) }]).unwrap(), [2]);
    }

    #[test]
    fn matches_brute_force_for_every_three_by_three_eligibility_mask() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for mask in 0..512 {
            let weights: [f64; 9] = std::array::from_fn(|i| {
                if (mask >> i) & 1 == 0 {
                    0.
                } else {
                    ((i * 5) % 9 + 1) as f64 / 16.
                }
            });
            let best = permutations
                .iter()
                .map(|p| weights[p[0]] + weights[3 + p[1]] + weights[6 + p[2]])
                .fold(0., f64::max);
            let actual = assign(&weights, 3);
            let score: f64 = actual
                .iter()
                .enumerate()
                .filter_map(|(i, j)| j.map(|j| weights[i * 3 + j]))
                .sum();
            assert_eq!(score, best);
        }
    }

    #[test]
    fn makes_room_for_new_tracks_before_evicting_recent_matches() {
        let mut t = MultiTracker::new(0.2, 1).unwrap();
        let mut frame: Vec<_> = (0..LIMIT).map(|x| at((x * 12) as f32)).collect();
        t.update(&frame).unwrap();
        frame[0] = at(-30.);
        let ids = t.update(&frame).unwrap();
        assert_eq!(ids[0], 257);
        assert_eq!(ids[1], 2);
        assert_eq!(t.tracks.len(), LIMIT);
        assert_eq!(t.update(&[at(0.), at(-30.)]).unwrap(), [258, 257]);
    }
}
