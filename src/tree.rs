use std::io;

use burn::prelude::*;
use burn::tensor::cast::ToElement;
use crossbeam_channel::Sender;
use rand::{prelude::*, rng};
use rand_distr::Dirichlet;
use tokio::sync::mpsc::UnboundedSender;
use crate::connect4::Connect4;
use crate::agent::AlphaZero;
use crate::parameters::{C_PUCT, DIRICHLET_ALPHA, DIRICHLET_EPSILON, NUM_SIMULATIONS, TEMPERATURE};
use crate::training::{AsyncInferenceRequest, AsyncPriorsCache, InferenceRequest, InferenceResult, PriorsCache};
use crate::viewer;

#[derive(Debug, Clone)]
pub struct MCTree {
    pub nodes: [Option<Box<MCTree>>; 7],
    pub moves: Vec<usize>,
    pub state: Connect4,

    pub policy: [f32; 7],
    pub visits: [f32; 7],
    pub scores: [f32; 7]
}

impl MCTree {
    pub fn init<B: Backend>(model: &AlphaZero<B>, game: Connect4, apply_noise: bool) -> Self {
        let legal_moves = game.get_legal_moves();
        let (policy_tensor, _value_tensor) = model.forward(game.to_tensor());
        let policy = policy_tensor.into_data()
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap();

        let policy = if apply_noise {
            apply_dirichlet_noise(policy)
        } else {
            policy
        };

        Self {
            nodes: [const { None }; 7],
            moves: legal_moves,
            state: game,

            policy,
            visits: [0.0; 7],
            scores: [0.0; 7]
        }
    }

    pub async fn async_init(sender: &UnboundedSender<AsyncInferenceRequest>, cache: &AsyncPriorsCache, game: &Connect4, apply_noise: bool) -> Self {
        let cache_reader = cache.read().await;
        if let Some(entry) = cache_reader.get(&game.get_state()) {
            Self::new(entry.policy, game, apply_noise)
        }
        else {
            drop(cache_reader);

            let (response_sender, response_receiver) = tokio::sync::oneshot::channel();
            sender.send(AsyncInferenceRequest {
                state: game.clone(),
                response_sender: response_sender,
            }).expect("Failed to send request!");

            let InferenceResult { policy, .. } = response_receiver.await.expect("No result provided!");
            Self::new(policy, game, apply_noise)
        }
    }

    pub fn init_parallel(sender: &Sender<InferenceRequest>, cache: &PriorsCache, game: &Connect4, apply_noise: bool) -> Self {
        let cache_reader = cache.read().expect("Impossible to acquire read lock!");
        if let Some(entry) = cache_reader.get(&game.get_state()) {
            Self::new(entry.policy, game, apply_noise)
        }
        else {
            // TRES IMPORTANT POUR PERMETTRE L'ECRITURE ET LE RENVOI DES REPONSES
            drop(cache_reader);

            let (response_sender, response_receiver) = crossbeam_channel::bounded(1);
            sender.send(InferenceRequest {
                state: game.clone(),
                response_sender: response_sender,
            }).expect("Failed to send request!");

            let InferenceResult { policy, .. } = response_receiver.recv().expect("No result provided!");
            Self::new(policy, game, apply_noise)
        }
    }

    pub fn new(policy: [f32; 7], state: &Connect4, apply_noise: bool) -> Self {
        let legal_moves = state.get_legal_moves();
        let policy = if apply_noise {
            apply_dirichlet_noise(policy)
        } else {
            policy
        };
        Self {
            nodes: [const { None }; 7],
            moves: legal_moves,
            state: state.clone(),

            policy,
            visits: [0.0; 7],
            scores: [0.0; 7]
        }
    }

    pub fn monte_carlo_tree_search<B: Backend>(&mut self, model: &AlphaZero<B>) -> [f32; 7] {
        for _i in 1..=NUM_SIMULATIONS{
            self.simulation(model);
        }
        let weights = self.visits.iter().map(|n| n.powf(1.0 / TEMPERATURE));
        let weights_sum = weights.clone().sum::<f32>();
        let improved_policy: Vec<f32> = weights.map(|x| x / weights_sum).collect();

        improved_policy.try_into().unwrap()
    }

    fn simulation<B: Backend>(&mut self, model: &AlphaZero<B>) -> f32 {
        let mut max_value = f32::NEG_INFINITY;
        let mut max_index = 0;

        let total_visits = self.visits.iter().sum::<f32>() + 1.0;

        for &i in &self.moves {
            let u_value = C_PUCT * self.policy[i] * total_visits.sqrt() / (1.0 + self.visits[i]);
            let q_value = if self.visits[i] > 0.0 { self.scores[i] / self.visits[i] } else { 0.0 };
            let value = q_value + u_value;

            if value > max_value {
                max_value = value;
                max_index = i;
            }
        }

        let value = if let Some(node) = &mut self.nodes[max_index] {
            -node.simulation(model)
        }
        else {
            -self.expand(model, max_index)
        };

        self.scores[max_index] += value;
        self.visits[max_index] += 1.0;
        value
    }

    fn expand<B: Backend>(&mut self, model: &AlphaZero<B>, max_index: usize) -> f32 {
        let mut leaf_state = self.state.clone();
        let action = max_index;
        match leaf_state.play(action) {
            Ok("Game in progress") => {
                let (policy_tensor, value_tensor) = model.forward(leaf_state.to_tensor());
                let policy = policy_tensor.into_data()
                    .into_vec()
                    .unwrap()
                    .try_into()
                    .unwrap();

                let value = value_tensor.into_scalar().to_f32();
                self.nodes[max_index] = Some(Box::new(Self::new(policy, &leaf_state, false)));

                value
            }
            Ok("Draw") => 0.0,
            Ok(_) => -1.0,
            Err(_) => unreachable!("Illegal move picked: {max_index}")
        }
    }

    pub fn traverse_new(mut self, action: usize, apply_noise: bool) -> Self {
        let new_tree_data = self.nodes[action].take()
            .expect("Attempted to traverse to a non-existent child node.");

        let policy = if apply_noise {
            apply_dirichlet_noise(new_tree_data.policy)
        } else {
            new_tree_data.policy
        };

        Self {
            nodes: [const { None }; 7],
            moves: new_tree_data.moves,
            state: new_tree_data.state,

            policy,
            visits: [0.0; 7],
            scores: [0.0; 7]
        }
    }

    pub fn max_subtree_depth(&self) -> usize {
        let max_child_depth = self.nodes
            .iter()
            .filter_map(|opt_node| opt_node.as_ref())
            .map(|child_node| child_node.max_subtree_depth())
            .max();

        match max_child_depth {
            Some(depth) => 1 + depth,
            None => 0,
        }
    }

    pub fn visualize(&self) -> io::Result<()> {
        viewer::run_viewer(self.clone())
    }


    pub fn parallel_monte_carlo_tree_search(&mut self, sender: &Sender<InferenceRequest>, cache: &PriorsCache) -> [f32; 7] {
        for _i in 1..=NUM_SIMULATIONS{
            self.parallel_simulation(sender, cache);
        }
        let weights = self.visits.iter().map(|n| n.powf(1.0 / TEMPERATURE));
        let weights_sum = weights.clone().sum::<f32>();
        let improved_policy: Vec<f32> = weights.map(|x| x / weights_sum).collect();

        improved_policy.try_into().unwrap()
    }

    fn parallel_simulation(&mut self, sender: &Sender<InferenceRequest>, cache: &PriorsCache) -> f32 {
        let mut max_value = f32::NEG_INFINITY;
        let mut max_index = 0;

        let total_visits = self.visits.iter().sum::<f32>() + 1.0;

        for &i in &self.moves {
            let u_value = C_PUCT * self.policy[i] * total_visits.sqrt() / (1.0 + self.visits[i]);
            let q_value = if self.visits[i] > 0.0 { self.scores[i] / self.visits[i] } else { 0.0 };
            let value = q_value + u_value;

            if value > max_value {
                max_value = value;
                max_index = i;
            }
        }

        let value = if let Some(node) = &mut self.nodes[max_index] {
            -node.parallel_simulation(sender, cache)
        }
        else {
            -self.parallel_expand(sender, cache, max_index)
        };

        self.scores[max_index] += value;
        self.visits[max_index] += 1.0;
        value
    }

    fn parallel_expand(&mut self, sender: &Sender<InferenceRequest>, cache: &PriorsCache, max_index: usize) -> f32 {
        let mut leaf_state = self.state.clone();
        let action = max_index;
        match leaf_state.play(action) {
            Ok("Game in progress") => {
                let cache_reader = cache.read().expect("Impossible to acquire read lock!");
                if let Some(entry) = cache_reader.get(&leaf_state.get_state()) {
                    self.nodes[max_index] = Some(Box::new(Self::new(entry.policy, &leaf_state, false)));
                    entry.value
                }
                else {
                    // TRES IMPORTANT POUR PERMETTRE L'ECRITURE ET LE RENVOI DES REPONSES
                    drop(cache_reader);

                    let (response_sender, response_receiver) = crossbeam_channel::bounded(1);
                    sender.send(InferenceRequest {
                        state: leaf_state.clone(),
                        response_sender: response_sender,
                    }).expect("Failed to send request!");

                    let InferenceResult { policy, value } = response_receiver.recv().expect("No result provided!");
                    self.nodes[max_index] = Some(Box::new(Self::new(policy, &leaf_state, false)));
                    value
                }
            }
            Ok("Draw") => 0.0,
            Ok(_) => -1.0,
            Err(_) => unreachable!("Illegal move picked: {max_index}")
        }
    }

    pub async fn async_monte_carlo_tree_search(&mut self, sender: &UnboundedSender<AsyncInferenceRequest>, cache: &AsyncPriorsCache) -> [f32; 7] {
        for _i in 1..=NUM_SIMULATIONS {
            self.async_simulation(sender, cache).await;
        }
        let weights = self.visits.iter().map(|n| n.powf(1.0 / TEMPERATURE));
        let weights_sum = weights.clone().sum::<f32>();
        let improved_policy: Vec<f32> = weights.map(|x| x / weights_sum).collect();

        improved_policy.try_into().unwrap()
    }

    async fn async_simulation(&mut self, sender: &UnboundedSender<AsyncInferenceRequest>, cache: &AsyncPriorsCache) -> f32 {
        let mut max_value = f32::NEG_INFINITY;
        let mut max_index = 0;

        let total_visits = self.visits.iter().sum::<f32>() + 1.0;

        for &i in &self.moves {
            let u_value = C_PUCT * self.policy[i] * total_visits.sqrt() / (1.0 + self.visits[i]);
            let q_value = if self.visits[i] > 0.0 { self.scores[i] / self.visits[i] } else { 0.0 };
            let value = q_value + u_value;

            if value > max_value {
                max_value = value;
                max_index = i;
            }
        }

        let value = if let Some(node) = &mut self.nodes[max_index] {
            -Box::pin(node.async_simulation(sender, cache)).await
        }
        else {
            -self.async_expand(sender, cache, max_index).await
        };

        self.scores[max_index] += value;
        self.visits[max_index] += 1.0;
        value
    }

    async fn async_expand(&mut self, sender: &UnboundedSender<AsyncInferenceRequest>, cache: &AsyncPriorsCache, max_index: usize) -> f32 {
        let mut leaf_state = self.state.clone();
        let action = max_index;
        match leaf_state.play(action) {
            Ok("Game in progress") => {
                let cache_reader = cache.read().await;
                if let Some(entry) = cache_reader.get(&leaf_state.get_state()) {
                    self.nodes[max_index] = Some(Box::new(Self::new(entry.policy, &leaf_state, false)));
                    entry.value
                }
                else {
                    drop(cache_reader);

                    let (response_sender, response_receiver) = tokio::sync::oneshot::channel();
                    sender.send(AsyncInferenceRequest {
                        state: leaf_state.clone(),
                        response_sender: response_sender,
                    }).expect("Failed to send request!");

                    let InferenceResult { policy, value } = response_receiver.await.expect("No result provided!");
                    self.nodes[max_index] = Some(Box::new(Self::new(policy, &leaf_state, false)));
                    value
                }
            }
            Ok("Draw") => 0.0,
            Ok(_) => -1.0,
            Err(_) => unreachable!("Illegal move picked: {max_index}")
        }
    }
}

fn apply_dirichlet_noise(policy: [f32; 7]) -> [f32; 7] {
    let mut rng = rng();
    let dirichlet = Dirichlet::new([DIRICHLET_ALPHA; 7]).expect("Failed to create Dirichlet distribution!");
    let noise = dirichlet.sample(&mut rng);

    let mut noisy_policy = [0.0; 7];
    for i in 0..7 {
        noisy_policy[i] = (1.0 - DIRICHLET_EPSILON) * policy[i] + DIRICHLET_EPSILON * noise[i];
    }

    noisy_policy
}