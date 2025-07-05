use std::collections::{HashMap, VecDeque};

use rand::prelude::*;

use crate::{connect4::Connect4, parameters::REPLAY_BUFFER_SIZE, training::EpisodeStep};


pub struct TrainingSample {
    pub state: Connect4,
    pub policy: [f32; 7],
    pub value: f32,
}

struct MemoryEntry {
    policy: [f32; 7],
    value: f32,
    visit_count: usize,
}

pub struct ReplayBuffer {
    buffer: HashMap<[[i32; 6]; 7], MemoryEntry>,
    order: VecDeque<Connect4>,
}

impl ReplayBuffer {

    pub fn new() -> Self {
        Self {
            buffer: HashMap::with_capacity(REPLAY_BUFFER_SIZE),
            order: VecDeque::with_capacity(REPLAY_BUFFER_SIZE),
        }
    }

    pub fn add(&mut self, step: EpisodeStep) -> usize {
        let state_key = step.state.get_state();

        if let Some(entry) = self.buffer.get_mut(&state_key) {
            let old_count = entry.visit_count as f32;
            let new_total_count = old_count + 1.0;

            entry.value = (entry.value * old_count + step.final_value) / new_total_count;

            for i in 0..entry.policy.len() {
                entry.policy[i] = (entry.policy[i] * old_count + step.improved_policy[i]) / new_total_count;
            }

            entry.visit_count += 1;

            0
        } else {
            if self.order.len() >= REPLAY_BUFFER_SIZE {
                if let Some(oldest_position) = self.order.pop_front() {
                    self.buffer.remove(&oldest_position.get_state());
                }
            }

            let new_entry = MemoryEntry {
                policy: step.improved_policy,
                value: step.final_value,
                visit_count: 1,
            };

            self.buffer.insert(state_key, new_entry);
            self.order.push_back(step.state);
            
            1
        }
    }

    pub fn sample(&self, batch_size: usize, rng: &mut impl Rng) -> Vec<TrainingSample> {
        let effective_batch_size = std::cmp::min(batch_size, self.order.len());
        if effective_batch_size == 0 {
            return Vec::new();
        }

        self.order
            .iter()
            .collect::<Vec<_>>()
            .choose_multiple(rng, effective_batch_size)
            .map(|game| {
                let entry = self.buffer.get(&game.get_state()).expect("Key from `order` should exist in `buffer`");
                TrainingSample {
                    state: (*game).clone(),
                    policy: entry.policy,
                    value: entry.value,
                }
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }
}