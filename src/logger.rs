// src/logger.rs

use std::{
    collections::VecDeque,
    io::{self, stdout},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crossbeam_channel::{Receiver, Sender};
use crossterm::{
    event::{self, Event, KeyCode},
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
    ExecutableCommand,
};
use ratatui::{
    prelude::*,
    widgets::{
        Axis, Block, Borders, Chart, Dataset, GraphType, Paragraph, Row, Table,
        Wrap,
    },
};

const LOG_BUFFER_SIZE: usize = 100;
const CHART_HISTORY_SIZE: usize = 200;

/// Messages sent from the training thread to the UI thread.
#[derive(Debug, Clone)]
pub enum MetricUpdate {
    IterationStart {
        iteration: usize,
    },
    SelfPlayFinished {
        duration: Duration,
        replay_buffer_size: usize,
        avg_game_len: f32,
    },
    TrainingFinished {
        duration: Duration,
        avg_policy_loss: f32,
        avg_value_loss: f32,
    },
    ValidationFinished {
        duration: Duration,
        win_rate: f32,
        elo_diff: f32,
    },
    GeneralLog(String),
    Shutdown,
}

/// Holds the complete state of the TUI.
#[derive(Debug, Clone)]
struct TuiState {
    current_iteration: usize,
    current_phase: String,
    should_quit: bool,
    log_messages: VecDeque<String>,

    // Data for charts
    policy_loss_history: VecDeque<(f64, f64)>,
    value_loss_history: VecDeque<(f64, f64)>,
    elo_history: VecDeque<(f64, f64)>,

    // Latest stats for table
    last_self_play_duration: Option<Duration>,
    last_train_duration: Option<Duration>,
    last_val_duration: Option<Duration>,
    replay_buffer_size: usize,
    avg_game_len: f32,
    latest_win_rate: f32,
}

impl TuiState {
    fn new() -> Self {
        Self {
            current_iteration: 0,
            current_phase: "Initializing...".to_string(),
            should_quit: false,
            log_messages: VecDeque::with_capacity(LOG_BUFFER_SIZE),
            policy_loss_history: VecDeque::new(),
            value_loss_history: VecDeque::new(),
            elo_history: VecDeque::from(vec![(0.0, 0.0)]), // Start at iteration 0 with 0 ELO diff
            last_self_play_duration: None,
            last_train_duration: None,
            last_val_duration: None,
            replay_buffer_size: 0,
            avg_game_len: 0.0,
            latest_win_rate: 0.0,
        }
    }

    fn add_log(&mut self, msg: String) {
        if self.log_messages.len() == LOG_BUFFER_SIZE {
            self.log_messages.pop_front();
        }
        self.log_messages.push_back(msg);
    }
    
    fn add_point(history: &mut VecDeque<(f64, f64)>, x: f64, y: f64) {
        if history.len() >= CHART_HISTORY_SIZE {
            history.pop_front();
        }
        history.push_back((x, y));
    }

    fn update(&mut self, update: MetricUpdate) {
        match update {
            MetricUpdate::IterationStart { iteration } => {
                self.current_iteration = iteration;
                self.current_phase = "Self-Play".to_string();
                self.add_log(format!("Starting Iteration {}", iteration));
            }
            MetricUpdate::SelfPlayFinished {
                duration,
                replay_buffer_size,
                avg_game_len,
            } => {
                self.current_phase = "Training".to_string();
                self.last_self_play_duration = Some(duration);
                self.replay_buffer_size = replay_buffer_size;
                self.avg_game_len = avg_game_len;
                self.add_log(format!("Self-play finished in {:?}", duration));
            }
            MetricUpdate::TrainingFinished {
                duration,
                avg_policy_loss,
                avg_value_loss,
            } => {
                self.current_phase = "Validation".to_string();
                self.last_train_duration = Some(duration);
                let iter_f64 = self.current_iteration as f64;
                Self::add_point(&mut self.policy_loss_history, iter_f64, avg_policy_loss as f64);
                Self::add_point(&mut self.value_loss_history, iter_f64, avg_value_loss as f64);
                self.add_log(format!("Training finished in {:?}", duration));
            }
            MetricUpdate::ValidationFinished {
                duration,
                win_rate,
                elo_diff,
            } => {
                self.current_phase = "Pending Next Iteration".to_string();
                self.last_val_duration = Some(duration);
                self.latest_win_rate = win_rate;
                let last_elo = self.elo_history.back().map_or(0.0, |&(_, y)| y);
                let new_elo = last_elo + elo_diff as f64;
                Self::add_point(&mut self.elo_history, self.current_iteration as f64, new_elo);
                self.add_log(format!("Validation finished in {:?}", duration));
            }
            MetricUpdate::GeneralLog(msg) => self.add_log(msg),
            MetricUpdate::Shutdown => {
                self.should_quit = true;
                self.add_log("Shutdown signal received.".to_string());
            }
        }
    }
}

/// The public interface for the logger.
pub struct TuiLogger {
    sender: Sender<MetricUpdate>,
    handle: Option<JoinHandle<io::Result<()>>>,
}

impl TuiLogger {
    pub fn new() -> Self {
        let (sender, receiver) = crossbeam_channel::unbounded();
        let state = Arc::new(Mutex::new(TuiState::new()));

        let ui_state = Arc::clone(&state);
        let handle = thread::spawn(move || run_ui_loop(receiver, ui_state));

        TuiLogger {
            sender,
            handle: Some(handle),
        }
    }

    /// Send a metric update to the UI thread.
    pub fn log(&self, update: MetricUpdate) {
        self.sender.send(update).ok(); // It's okay if the receiver has disconnected.
    }

    /// Gracefully stop the UI thread.
    pub fn stop(mut self) {
        self.log(MetricUpdate::Shutdown);
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap().unwrap();
        }
    }
}

fn run_ui_loop(
    receiver: Receiver<MetricUpdate>,
    state: Arc<Mutex<TuiState>>,
) -> io::Result<()> {
    stdout().execute(EnterAlternateScreen)?;
    enable_raw_mode()?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout()))?;
    terminal.clear()?;

    let mut last_tick = Instant::now();
    let tick_rate = Duration::from_millis(33); // ~30 FPS

    loop {
        // 1. Handle events and updates
        while let Ok(update) = receiver.try_recv() {
            let is_shutdown = matches!(update, MetricUpdate::Shutdown);
            state.lock().unwrap().update(update);
            if is_shutdown {
                break;
            }
        }

        // 2. Draw the UI
        terminal.draw(|frame| {
            let state_guard = state.lock().unwrap();
            ui(frame, &state_guard);
        })?;

        // 3. Handle user input
        if crossterm::event::poll(tick_rate.saturating_sub(last_tick.elapsed()))? {
            if let Event::Key(key) = event::read()? {
                if key.code == KeyCode::Char('q') {
                    state.lock().unwrap().should_quit = true;
                }
            }
        }
        
        if last_tick.elapsed() >= tick_rate {
            last_tick = Instant::now();
        }

        if state.lock().unwrap().should_quit {
            break;
        }
    }

    // Restore terminal
    stdout().execute(LeaveAlternateScreen)?;
    disable_raw_mode()?;
    Ok(())
}

fn ui(frame: &mut Frame, state: &TuiState) {
    let main_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Title
            Constraint::Min(0),    // Main content
            Constraint::Length(8), // Log panel
        ])
        .split(frame.area());

    let title = Paragraph::new(format!(
        "AlphaZero Training | Iteration: {} | Phase: {}",
        state.current_iteration, state.current_phase
    ))
    .style(Style::default().fg(Color::Yellow))
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(title, main_layout[0]);

    let content_layout = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
        .split(main_layout[1]);
    
    // Left side: Stats Table
    render_stats_table(frame, content_layout[0], state);
    
    // Right side: Charts
    render_charts(frame, content_layout[1], state);

    // Bottom: Log Messages
    let log_text: Vec<Line> = state
        .log_messages
        .iter()
        .map(|msg| Line::from(msg.as_str()))
        .collect();

    let log_panel = Paragraph::new(log_text)
        .wrap(Wrap { trim: true })
        .block(Block::default().title("Logs (Press 'q' to quit)").borders(Borders::ALL));
    frame.render_widget(log_panel, main_layout[2]);
}

fn render_stats_table(frame: &mut Frame, area: Rect, state: &TuiState) {
    let block = Block::default().title("Live Metrics").borders(Borders::ALL);
    
    let f = |d: Option<Duration>| d.map_or("N/A".to_string(), |v| format!("{:.2?}", v));

    let rows = vec![
        Row::new(vec![String::from("Replay Buffer Size"), state.replay_buffer_size.to_string()]),
        Row::new(vec![String::from("Avg Game Length"), format!("{:.1}", state.avg_game_len)]),
        Row::new(vec![String::from("Last Win Rate % (vs prev)"), format!("{:.2}", state.latest_win_rate * 100.0)]),
        Row::new(vec![String::from("----------"), String::from("----------")]),
        Row::new(vec![String::from("Self-Play Time"), f(state.last_self_play_duration)]),
        Row::new(vec![String::from("Training Time"), f(state.last_train_duration)]),
        Row::new(vec![String::from("Validation Time"), f(state.last_val_duration)]),
    ];

    let table = Table::new(rows, [Constraint::Percentage(60), Constraint::Percentage(40)])
        .block(block)
        .style(Style::default().fg(Color::White));

    frame.render_widget(table, area);
}

fn render_charts(frame: &mut Frame, area: Rect, state: &TuiState) {
    let chart_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    // Loss Chart
    let policy_loss = state.policy_loss_history.iter().cloned().collect::<Vec<_>>();
    let value_loss = state.value_loss_history.iter().cloned().collect::<Vec<_>>();
    let datasets_loss = vec![
        Dataset::default()
            .name("Policy Loss")
            .marker(symbols::Marker::Braille)
            .style(Style::default().fg(Color::Cyan))
            .data(&policy_loss),
        Dataset::default()
            .name("Value Loss")
            .marker(symbols::Marker::Braille)
            .style(Style::default().fg(Color::Magenta))
            .data(&value_loss),
    ];
    let [min_x, max_x] = get_x_bounds(&[&state.policy_loss_history, &state.value_loss_history]);
    let loss_chart = Chart::new(datasets_loss)
        .block(Block::default().title("Loss History").borders(Borders::ALL))
        .x_axis(Axis::default().title("Iteration").bounds([min_x, max_x]))
        .y_axis(Axis::default().title("Loss").bounds([0.0, 2.0]));

    frame.render_widget(loss_chart, chart_layout[0]);
    
    // ELO Chart
    let elo_history = state.elo_history.iter().cloned().collect::<Vec<_>>();
    let datasets_elo = vec![
        Dataset::default()
            .name("ELO Difference")
            .marker(symbols::Marker::Dot)
            .graph_type(GraphType::Line)
            .style(Style::default().fg(Color::Green))
            .data(&elo_history),
    ];
    let [min_x, max_x] = get_x_bounds(&[&state.elo_history]);
    let elo_chart = Chart::new(datasets_elo)
        .block(Block::default().title("ELO Tracker (vs Best Model)").borders(Borders::ALL))
        .x_axis(Axis::default().title("Iteration").bounds([min_x, max_x]))
        .y_axis(Axis::default().title("ELO"));

    frame.render_widget(elo_chart, chart_layout[1]);
}

fn get_x_bounds(histories: &[&VecDeque<(f64, f64)>]) -> [f64; 2] {
    let first_x = histories.iter().filter_map(|h| h.front().map(|(x, _)| *x)).fold(f64::INFINITY, f64::min);
    let last_x = histories.iter().filter_map(|h| h.back().map(|(x, _)| *x)).fold(f64::NEG_INFINITY, f64::max);
    
    if first_x.is_infinite() || last_x.is_infinite() {
        [0.0, 1.0]
    } else {
        [first_x, last_x.max(first_x + 1.0)] // ensure range is at least 1
    }
}