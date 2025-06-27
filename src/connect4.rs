use std::{fmt, vec};
use burn::prelude::*;

#[derive(Clone)]
pub struct Connect4 {
    board: [[i32; 6]; 7],
    total_moves: usize,
    turn: f32
}

impl Connect4 {
    pub fn new() -> Self {
        return Self {
            board: [[0; 6]; 7],
            total_moves: 0,
            turn: 1.0
        }
    }

    fn won(&self, col: usize, row: usize) -> bool {
        let player = self.board[col][row];
        if player == 0 {
            return false;
        }

        let directions = [(1, 0), (0, 1), (1, 1), (1, -1)];

        for (dc, dr) in directions.into_iter() {
            let count = 1 +
                self.count_in_direction(col, row, dc, dr) +
                self.count_in_direction(col, row, -dc, -dr);

            if count >= 4 {
                return true;
            }
        }

        false
    }

    fn count_in_direction(&self, start_col: usize, start_row: usize, dc: i32, dr: i32) -> usize {
        let player = self.board[start_col][start_row];
        let mut count = 0;
        let mut c = start_col as i32 + dc;
        let mut r = start_row as i32 + dr;

        while c >= 0 && c < 7 && r >= 0 && r < 6 {
            if self.board[c as usize][r as usize] == player {
                count += 1;
            } else {
                break;
            }
            c += dc;
            r += dr;
        }
        count
    }

    pub fn play(&mut self, column: usize) -> Result<&'static str, &'static str> {
        if column >= 7 {
            return Err("Invalid column index!");
        }

        for row in 0..6 {
            if self.board[column][row] as f32 == 0.0 {
                self.board[column][row] = self.turn as i32;
                self.total_moves += 1;

                if self.won(column, row) {
                    let winner_message = if self.turn == 1.0 {
                        "P1 Win"
                    } else {
                        "P2 Win"
                    };
                    return Ok(winner_message);
                }

                if self.total_moves == 7 * 6 {
                    return Ok("Draw");
                }

                self.turn = -self.turn;
                return Ok("Game in progress");
            }
        }

        Err("Illegal move: Column is full!")
    }

    pub fn get_legal_moves(&self) -> Vec<usize> {
        let mut moves = vec![];
        for column in 0..7 {
            if self.board[column][5] == 0 {
                moves.push(column);
            }
        }
        moves
    }

    pub fn get_total_moves(&self) -> usize {
        self.total_moves
    }

    pub fn get_turn(&self) -> f32 {
        self.turn
    }

    pub fn get_state(&self) -> [[i32; 6]; 7] {
        self.board
    }

    pub fn to_tensor<B: Backend>(&self) -> Tensor<B, 4> {
        let mut tensor_data = [[[[0.0f32; 6]; 7]; 2]; 1]; // Two channels

        let my_piece = self.turn as i32;
        let opponent_piece = -self.turn as i32;

        for c in 0..7 {
            for r in 0..6 {
                if self.board[c][r] == my_piece {
                    // Channel 0: My pieces
                    tensor_data[0][0][c][r] = 1.0;
                } else if self.board[c][r] == opponent_piece {
                    // Channel 1: Opponent's pieces
                    tensor_data[0][1][c][r] = 1.0;
                }
            }
        }

        Tensor::<B, 4>::from_floats(tensor_data, &B::Device::default())
    }

    pub fn display(&self) {
        println!("{}", self.to_string());
    }
}

impl fmt::Display for Connect4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  ╭───────────────╮")?;

        for row in (0..6).rev() {
            write!(f, "  │ ")?;
            for column in 0..7 {
                let piece = self.board[column][row];
                let symbol = match piece {
                    1 => 'X',
                    -1 => 'O',
                    _ => '·',
                };
                write!(f, "{} ", symbol)?;
            }
            writeln!(f, "│")?;
        }

        writeln!(f, "  ├───────────────┤")?;
        writeln!(f, "  │ 0 1 2 3 4 5 6 │")?;
        writeln!(f, "  ╰───────────────╯")?;

        let current_player = if self.turn == 1.0 { "X (P1)" } else { "O (P2)" };
        write!(f, "Turn: {} ({})", self.total_moves + 1, current_player)?;

        Ok(())
    }
}