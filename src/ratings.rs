use std::{collections::HashMap, sync::{Arc, RwLock}, thread};

use crate::{parameters::TOURNAMENT_GAMES, training::{process_parallel_batch, InferenceRequest, PriorsCache}, validation::{play_parallel_game, ParallelPlayer, Player}};
use burn::prelude::*;
use rayon::prelude::*;


pub fn compute_elo_rankings<B: Backend, const D: usize>(players: [Player<B>; D]) {
    let mut winrate_matrix = [[0.5; D]; D];
    for i in 0..D {
        for j in 0..i {
            println!("Computing match {i} vs {j}");
            let winrate = compute_winrate_parallel(&players[i], &players[j]);
            winrate_matrix[j][i] = 1.0 - winrate;
            winrate_matrix[i][j] = winrate;
        }
    }
    println!();

    let elo_rankings = compute_elos(&winrate_matrix);

    let mut max_name_len = 0;
    let player_names: Vec<String> = (0..D)
        .map(|i| {
            let name = match &players[i] {
                Player::Model(_) => format!("Model {}", i),
                Player::Greedy => format!("Greedy {}", i),
                Player::Random => format!("Random {}", i),
                _ => panic!("Invalid player!")
            };
            max_name_len = usize::max(max_name_len, name.len());
            name
        })
        .collect();

    println!("\n\n{:-^width$}", " Tournament Results ", width = 80);

    println!("\n--- Winrate Matrix (%) ---");
    const CELL_WIDTH: usize = 7;

    print!("{:<width$}", "", width = max_name_len + 2);
    for name in &player_names {
        print!("{:^width$}", name, width = CELL_WIDTH);
    }
    println!();

    for i in 0..D {
        print!("{:<width$}|", player_names[i], width = max_name_len + 1);
        for j in 0..D {
            if i == j {
                print!("{:^width$}", "-", width = CELL_WIDTH);
            } else {
                let percent = winrate_matrix[i][j] * 100.0;
                print!("{:^width$.1}", percent, width = CELL_WIDTH);
            }
        }
        println!();
    }

    println!("\n--- Final Elo Rankings ---");

    let mut ranked_players: Vec<_> = player_names
        .into_iter()
        .zip(elo_rankings.into_iter())
        .collect();

    ranked_players.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    println!(
        "{:<5} | {:<width$} | {:<10}",
        "Rank",
        "Player",
        "Elo",
        width = max_name_len
    );
    println!(
        "{:-<5}-+-{:-<width$}-+-{:-<10}",
        "",
        "",
        "",
        width = max_name_len
    );

    for (i, (name, elo)) in ranked_players.iter().enumerate() {
        let elo_str = if name.ends_with(" 0") {
            format!("{:.0} (Baseline)", elo)
        } else {
            format!("{:.0}", elo.round())
        };

        println!(
            "{:<5} | {:<width$} | {}",
            format!("{}.", i + 1),
            name,
            elo_str,
            width = max_name_len
        );
    }
    println!("{:-^width$}", " End of Report ", width = 80);
}

fn compute_winrate_parallel<B: Backend>(player_1: &Player<B>, player_2: &Player<B>) -> f32 {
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
        let results = (0..TOURNAMENT_GAMES).into_par_iter().map(|i| {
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

    let results = handle.join().expect("Validation failed!");
    let mut win_player_1 = 0.0;

    for result in results {
        if result > 0.0 {
            win_player_1 += 1.0;
        } else if result == 0.0 {
            win_player_1 += 0.5;
        }
    }

    let winrate = win_player_1 / TOURNAMENT_GAMES as f32;
    winrate
}

fn compute_elos<const D: usize>(winrate_matrix: &[[f32; D]; D]) -> [f32; D] {
    const LEARNING_RATE: f32 = 8.0;
    const ITERATIONS: usize = 1000;

    let mut elos = [0.0f32; D];

    for _ in 0..ITERATIONS {
        let prev_elos = elos;

        for i in 1..D {
            let mut actual_score = 0.0;
            let mut expected_score = 0.0;

            for j in 0..D {
                if i == j {
                    continue;
                }

                actual_score += winrate_matrix[i][j];

                let elo_diff = prev_elos[j] - prev_elos[i];
                expected_score += 1.0 / (1.0 + 10.0_f32.powf(elo_diff / 400.0));
            }

            let elo_update = LEARNING_RATE * (actual_score - expected_score);
            elos[i] += elo_update;
        }
    }

    elos
}