use std::io;

use crate::{agent::AlphaZero, connect4::Connect4, parameters::{EVALUATION_GAMES, VALIDATION_GAMES, WIN_RATE_THRESHOLD}, tree::MCTree};
use burn::prelude::*;
use rand::prelude::*;
use rand::{distr::weighted::WeightedIndex, seq::IndexedRandom};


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
                let mut search_tree = MCTree::init(model, game.clone());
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
                                println!("Invalid column. Please enter a number between 1 and 7.");
                            }
                        }
                        Err(_) => {
                            println!("Invalid input. Please enter a number.");
                        }
                    }
                }
            }
            Player::Greedy => {
                let mut greedy_game = game.clone();
                let legal_moves = greedy_game.get_legal_moves();
                let mut selected_move = None;
                for &action in &legal_moves {
                    match greedy_game.play(action) {
                        Ok("P1 Win") | Ok("P2 Win") => selected_move = Some(action),
                        _ => continue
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

pub fn validate_model<B: Backend>(old_model: AlphaZero<B>, new_model: AlphaZero<B>) -> bool {
    println!("--- Starting Validation ---");
    let mut new_model_wins = 0.0;
    let mut draws = 0.0;

    let old_player = Player::Model(old_model);
    let new_player = Player::Model(new_model);
    
    for i in 0..VALIDATION_GAMES {
        let result = if i % 2 == 0 {
            play_one_game(&new_player, &old_player, 6)
        } else {
            -play_one_game(&old_player, &new_player, 6)
        };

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

pub fn evaluate_model<B: Backend>(model: AlphaZero<B>) {
    println!("--- Starting Evaluation ---");
    let mut model_wins = 0.0;
    let mut draws = 0.0;

    let ai_player = Player::Model(model);
    let greedy_player = Player::Greedy;
    
    for i in 0..EVALUATION_GAMES {
        let result = if i % 2 == 0 {
            play_one_game(&ai_player, &greedy_player, 0)
        } else {
            -play_one_game(&greedy_player, &ai_player, 0)
        };

        if result > 0.0 {
            model_wins += 1.0;
        } else if result == 0.0 {
            draws += 1.0;
        }
    }

    let greedy_bot_wins = EVALUATION_GAMES as f32 - model_wins - draws;
    let model_win_rate = model_wins / EVALUATION_GAMES as f32;
    let draw_rate = draws / EVALUATION_GAMES as f32;
    let loss_rate = greedy_bot_wins / EVALUATION_GAMES as f32;

    println!("Evaluation Complete. Results over {} games:", EVALUATION_GAMES);
    println!("  - Model Wins:       {} ({:.2}%)", model_wins, model_win_rate * 100.0);
    println!("  - Greedy Wins:      {} ({:.2}%)", greedy_bot_wins, loss_rate * 100.0);
    println!("  - Draws:            {} ({:.2}%)", draws, draw_rate * 100.0);
}