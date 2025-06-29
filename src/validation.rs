use std::{collections::HashMap, io, sync::{Arc, RwLock}, thread};

use crate::{agent::AlphaZero, connect4::Connect4, parameters::{EVALUATION_GAMES, VALIDATION_GAMES, WIN_RATE_THRESHOLD}, training::{process_parallel_batch, InferenceRequest, PriorsCache}, tree::MCTree};
use burn::prelude::*;
use crossbeam_channel::Sender;
use rand::prelude::*;
use rand::{distr::weighted::WeightedIndex, seq::IndexedRandom};
use rayon::prelude::*;


pub enum Player<B: Backend> {
    Model(AlphaZero<B>),
    Human,
    Greedy,
    Random,
}

pub fn play_one_game<B: Backend>(player1: &Player<B>, player2: &Player<B>, num_stochastic_moves: usize) -> f32 {
    let mut game = Connect4::new();
    let mut rng = rand::rng();
    let players = [player1, player2];

    loop {
        let current_player_idx = if game.get_turn() > 0.0 { 0 } else { 1 };
        let current_player = players[current_player_idx];

        let action_index = match current_player {
            Player::Model(model) => {
                let mut search_tree = MCTree::init(model, game.clone(), false);
                let improved_policy = search_tree.monte_carlo_tree_search(model);

                if game.get_total_moves() >= num_stochastic_moves {
                    improved_policy
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                        .map(|(index, _)| index)
                        .unwrap()
                }
                else {
                    let distribution = WeightedIndex::new(&improved_policy).unwrap();
                    distribution.sample(&mut rng)
                }
            }
            Player::Human => {
                game.display();
                let legal_moves = game.get_legal_moves();
                let current_player_symbol = if game.get_turn() == 1.0 { 'X' } else { 'O' };
                println!("Turn: Player {}", current_player_symbol);
                println!("Enter column (0-6): ");

                loop {
                    let mut input = String::new();
                    io::stdin().read_line(&mut input).expect("Failed to read line");
                    match input.trim().parse::<usize>() {
                        Ok(num) => {
                            if num <= 6 {
                                if legal_moves.contains(&num) {
                                    println!("");
                                    break num
                                }
                                else {
                                    println!("You made an illegal move!");
                                }
                            } else {
                                println!("Invalid column. Please enter a number between 0 and 6.");
                            }
                        }
                        Err(_) => {
                            println!("Invalid input. Please enter a number.");
                        }
                    }
                }
            }
            Player::Greedy => {
                let legal_moves = game.get_legal_moves();
                let mut selected_move = None;
                for &action in &legal_moves {
                    let mut greedy_game = game.clone();
                    if let Ok("P1 Win") | Ok("P2 Win") = greedy_game.play(action) {
                        selected_move = Some(action);
                        break
                    }
                }

                if let Some(action) = selected_move {
                    action
                }
                else {
                    *legal_moves.choose(&mut rng).unwrap()
                }
            }
            Player::Random => {
                let legal_moves = game.get_legal_moves();
                *legal_moves.choose(&mut rng).unwrap()
            }
        };

        match game.play(action_index) {
            Ok("Draw") => return 0.0,
            Ok("P1 Win") => return 1.0,
            Ok("P2 Win") => return -1.0,
            Err(_) => {
                let player_name = match current_player {
                    Player::Model(_) => "MCTS AI",
                    Player::Human => "Human player",
                    Player::Greedy => "Greedy Bot",
                    Player::Random => "Random Bot",
                };
                panic!("{} played an illegal move!", player_name);
            }
            Ok(_) => continue,
        }
    }
}

pub enum ParallelPlayer {
    Model(Sender<InferenceRequest>, PriorsCache),
    Greedy,
    Random
}

pub fn play_parallel_game(player1: &ParallelPlayer, player2: &ParallelPlayer, num_stochastic_moves: usize) -> f32 {
    let mut game = Connect4::new();
    let mut rng = rand::rng();
    let players = [player1, player2];

    loop {
        let current_player_idx = if game.get_turn() > 0.0 { 0 } else { 1 };
        let current_player = players[current_player_idx];

        let action_index = match current_player {
            ParallelPlayer::Model(sender, cache) => {
                let mut search_tree = MCTree::init_parallel(sender, cache, &game, false);
                let improved_policy = search_tree.parallel_monte_carlo_tree_search(sender, cache);

                if game.get_total_moves() >= num_stochastic_moves {
                    improved_policy
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                        .map(|(index, _)| index)
                        .unwrap()
                }
                else {
                    let distribution = WeightedIndex::new(&improved_policy).unwrap();
                    distribution.sample(&mut rng)
                }
            }
            ParallelPlayer::Greedy => {
                let legal_moves = game.get_legal_moves();
                let mut selected_move = None;
                for &action in &legal_moves {
                    let mut greedy_game = game.clone();
                    if let Ok("P1 Win") | Ok("P2 Win") = greedy_game.play(action) {
                        selected_move = Some(action);
                        break
                    }
                }

                if let Some(action) = selected_move {
                    action
                }
                else {
                    *legal_moves.choose(&mut rng).unwrap()
                }
            }
            ParallelPlayer::Random => {
                let legal_moves = game.get_legal_moves();
                *legal_moves.choose(&mut rng).unwrap()
            }
        };

        match game.play(action_index) {
            Ok("Draw") => return 0.0,
            Ok("P1 Win") => return 1.0,
            Ok("P2 Win") => return -1.0,
            Err(_) => {
                let player_name = match current_player {
                    ParallelPlayer::Model(_, _) => "MCTS AI",
                    ParallelPlayer::Greedy => "Greedy Bot",
                    ParallelPlayer::Random => "Random Bot"
                };
                panic!("{} played an illegal move!", player_name);
            }
            Ok(_) => continue,
        }
    }
}

pub fn validate_model_parallel<B: Backend>(old_model: AlphaZero<B>, new_model: AlphaZero<B>) -> bool {
    println!("--- Starting Validation ---");
    let (sender_old, receiver_old) = crossbeam_channel::unbounded::<InferenceRequest>();
    let (sender_new, receiver_new) = crossbeam_channel::unbounded::<InferenceRequest>();
    let cache_old: PriorsCache = Arc::new(RwLock::new(HashMap::new()));
    let cache_new: PriorsCache = Arc::new(RwLock::new(HashMap::new()));

    let old_player = ParallelPlayer::Model(sender_old, Arc::clone(&cache_old));
    let new_player = ParallelPlayer::Model(sender_new, Arc::clone(&cache_new));
    let handle = thread::spawn(move || {
        let results = (0..VALIDATION_GAMES).into_par_iter().map(|i| {
            let result = if i % 2 == 0 {
                play_parallel_game(&new_player, &old_player, 6)
            } else {
                -play_parallel_game(&old_player, &new_player, 6)
            };
            result
        }).collect::<Vec<_>>();

        results
    });

    let mut requests_batch_new = vec![];
    let mut requests_batch_old = vec![];
    while !handle.is_finished() {
        crossbeam_channel::select! {
            recv(receiver_new) -> msg => if let Ok(request) = msg {
                requests_batch_new.push(request);
                if receiver_new.is_empty() {
                    process_parallel_batch(&mut requests_batch_new, &new_model, &cache_new);
                }
            },
            recv(receiver_old) -> msg => if let Ok(request) = msg {
                requests_batch_old.push(request);
                if receiver_old.is_empty() {
                    process_parallel_batch(&mut requests_batch_old, &old_model, &cache_old);
                }
            }
        }
    }

    let results = handle.join().expect("Validation failed!");
    let mut new_model_wins = 0.0;
    let mut draws = 0.0;

    for result in results {
        if result > 0.0 {
            new_model_wins += 1.0;
        } else if result == 0.0 {
            draws += 1.0;
        }
    }

    let win_rate = (new_model_wins + draws / 2.0) / VALIDATION_GAMES as f32;
    let old_model_wins = VALIDATION_GAMES as f32 - new_model_wins - draws;
    let model_win_rate = new_model_wins / VALIDATION_GAMES as f32;
    let draw_rate = draws / VALIDATION_GAMES as f32;
    let loss_rate = old_model_wins / VALIDATION_GAMES as f32;

    println!("Validation complete. New model win rate: {:.2}%", win_rate * 100.0);
    println!("  - New Model Wins:   {} ({:.2}%)", new_model_wins, model_win_rate * 100.0);
    println!("  - Old Model Wins:   {} ({:.2}%)", old_model_wins, loss_rate * 100.0);
    println!("  - Draws:            {} ({:.2}%)", draws, draw_rate * 100.0);

    if win_rate > WIN_RATE_THRESHOLD {
        println!("New model is better. Accepting update.");
        true
    } else {
        println!("New model is not better. Rejecting update.");
        false
    }
}

pub fn evaluate_model_parallel<B: Backend>(player_1: &Player<B>, player_2: &Player<B>) {
    println!("--- Starting Evaluation ---");
    let (sender_1, receiver_1) = crossbeam_channel::unbounded::<InferenceRequest>();
    let (sender_2, receiver_2) = crossbeam_channel::unbounded::<InferenceRequest>();
    let cache_1: PriorsCache = Arc::new(RwLock::new(HashMap::new()));
    let cache_2: PriorsCache = Arc::new(RwLock::new(HashMap::new()));

    let parallel_player_1 = match player_1 {
        Player::Model(_) => {
            ParallelPlayer::Model(sender_1, Arc::clone(&cache_1))
        }
        Player::Greedy => {
            drop(sender_1);
            ParallelPlayer::Greedy
        },
        Player::Random => {
            drop(sender_1);
            ParallelPlayer::Random
        },
        _ => panic!("Unable to compute winrate of this player!")
    };

    let parallel_player_2 = match player_2 {
        Player::Model(_) => {
            ParallelPlayer::Model(sender_2, Arc::clone(&cache_2))
        }
        Player::Greedy => {
            drop(sender_2);
            ParallelPlayer::Greedy
        },
        Player::Random => {
            drop(sender_2);
            ParallelPlayer::Random
        },
        _ => panic!("Unable to compute winrate of this player!")
    };
    
    let handle = thread::spawn(move || {
        let results = (0..EVALUATION_GAMES).into_par_iter().map(|i| {
            let result = if i % 2 == 0 {
                play_parallel_game(&parallel_player_1, &parallel_player_2, 6)
            } else {
                -play_parallel_game(&parallel_player_2, &parallel_player_1, 6)
            };
            result
        }).collect::<Vec<_>>();

        results
    });

    let mut requests_batch_1 = vec![];
    let mut requests_batch_2 = vec![];
    while !handle.is_finished() {
        crossbeam_channel::select! {
            recv(receiver_1) -> msg => if let Ok(request) = msg {
                requests_batch_1.push(request);
                if receiver_1.is_empty() {
                    let Player::Model(model_1) = player_1 else { unreachable!("No request if no model!") };
                    process_parallel_batch(&mut requests_batch_1, model_1, &cache_1);
                }
            },
            recv(receiver_2) -> msg => if let Ok(request) = msg {
                requests_batch_2.push(request);
                if receiver_2.is_empty() {
                    let Player::Model(model_2) = player_2 else { unreachable!("No request if no model!") };
                    process_parallel_batch(&mut requests_batch_2, model_2, &cache_2);
                }
            }
        }
    }

    let results = handle.join().expect("Evaluation failed!");
    let mut model_wins = 0.0;
    let mut draws = 0.0;

    for result in results {
        if result > 0.0 {
            model_wins += 1.0;
        } else if result == 0.0 {
            draws += 1.0;
        }
    }

    let win_rate = (model_wins + draws / 2.0) / EVALUATION_GAMES as f32;
    let opponent_bot_wins = EVALUATION_GAMES as f32 - model_wins - draws;
    let model_win_rate = model_wins / EVALUATION_GAMES as f32;
    let draw_rate = draws / EVALUATION_GAMES as f32;
    let loss_rate = opponent_bot_wins / EVALUATION_GAMES as f32;

    println!("Evaluation complete. New model win rate: {:.2}%", win_rate * 100.0);
    println!("  - Model Wins:       {} ({:.2}%)", model_wins, model_win_rate * 100.0);
    println!("  - Opponent Wins:      {} ({:.2}%)", opponent_bot_wins, loss_rate * 100.0);
    println!("  - Draws:            {} ({:.2}%)", draws, draw_rate * 100.0);
}