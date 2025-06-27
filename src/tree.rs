use std::io;

use burn::prelude::*;
use burn::tensor::cast::ToElement;
use crossbeam_channel::Sender;
use crate::connect4::Connect4;
use crate::agent::AlphaZero;
use crate::parameters::{C_PUCT, NUM_SIMULATIONS, TEMPERATURE};
use crate::training::{InferenceRequest, InferenceResult};
use crate::viewer;

pub struct MCTree {
    pub nodes: [Option<Box<MCTree>>; 7],
    pub moves: Vec<usize>,
    pub state: Connect4,

    pub policy: [f32; 7],
    pub visits: [f32; 7],
    pub scores: [f32; 7]
}

impl MCTree {
    pub fn init<B: Backend>(model: &AlphaZero<B>, game: Connect4) -> Self {
        let legal_moves = game.get_legal_moves();
        let (policy_tensor, _value_tensor) = model.forward(game.to_tensor());
        let policy = policy_tensor.into_data()
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap();

        Self {
            nodes: [const { None }; 7],
            moves: legal_moves,
            state: game,

            policy,
            visits: [0.0; 7],
            scores: [0.0; 7]
        }
    }

    pub fn new(policy: [f32; 7], state: &Connect4) -> Self {
        let legal_moves = state.get_legal_moves();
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
                self.nodes[max_index] = Some(Box::new(Self::new(policy, &leaf_state)));

                value
            }
            Ok("Draw") => 0.0,
            Ok(_) => -1.0,
            Err(_) => unreachable!("Illegal move picked: {max_index}")
        }
    }

    pub fn traverse(&mut self, action: usize) -> &mut Self {
        self.nodes[action]
            .as_mut()
            .expect("Attempted to traverse to a non-existent child node.")
    }

    pub fn traverse_new(mut self, action: usize) -> Self {
        let new_tree_data = self.nodes[action].take()
            .expect("Attempted to traverse to a non-existent child node.");

        Self {
            nodes: [const { None }; 7],
            moves: new_tree_data.moves,
            state: new_tree_data.state,

            policy: new_tree_data.policy,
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
        viewer::run_viewer(self)
    }


    pub fn parallel_monte_carlo_tree_search<B: Backend>(&mut self, sender: &Sender<InferenceRequest<B>>) -> [f32; 7] {
        for _i in 1..=NUM_SIMULATIONS{
            self.parallel_simulation(sender);
        }
        let weights = self.visits.iter().map(|n| n.powf(1.0 / TEMPERATURE));
        let weights_sum = weights.clone().sum::<f32>();
        let improved_policy: Vec<f32> = weights.map(|x| x / weights_sum).collect();

        improved_policy.try_into().unwrap()
    }

    fn parallel_simulation<B: Backend>(&mut self, sender: &Sender<InferenceRequest<B>>) -> f32 {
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
            -node.parallel_simulation(sender)
        }
        else {
            -self.parallel_expand(sender, max_index)
        };

        self.scores[max_index] += value;
        self.visits[max_index] += 1.0;
        value
    }

    fn parallel_expand<B: Backend>(&mut self, sender: &Sender<InferenceRequest<B>>, max_index: usize) -> f32 {
        let mut leaf_state = self.state.clone();
        let action = max_index;
        match leaf_state.play(action) {
            Ok("Game in progress") => {
                let (response_sender, response_receiver) = crossbeam_channel::bounded(1);
                sender.send(InferenceRequest {
                    state: leaf_state.to_tensor(),
                    response_sender: response_sender,
                }).expect("Failed to send request!");

                let InferenceResult { policy, value } = response_receiver.recv().expect("No result provided!");
                self.nodes[max_index] = Some(Box::new(Self::new(policy, &leaf_state)));

                value
            }
            Ok("Draw") => 0.0,
            Ok(_) => -1.0,
            Err(_) => unreachable!("Illegal move picked: {max_index}")
        }
    }
}