use crate::connect4::Connect4;
use crate::parameters::C_PUCT;
use crate::tree::MCTree;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    prelude::*,
    widgets::*,
};
use std::io::{self, Stdout};

#[derive(Debug, Clone)]
pub struct TreeViewerState {
    tree: MCTree,
    path_indices: Vec<usize>,
    selected_action_index: usize,
}

impl TreeViewerState {
    pub fn new(search_tree: MCTree) -> Self {
        Self {
            tree: search_tree,
            path_indices: vec![],
            selected_action_index: 0,
        }
    }

    fn current_node(&self) -> &MCTree {
        let mut current = &self.tree;
        for &index in &self.path_indices {
            current = current.nodes[index]
                .as_ref()
                .expect("Path contained an index to a non-existent node");
        }
        current
    }

    pub fn next_action(&mut self) {
        self.selected_action_index = (self.selected_action_index + 1) % 7;
    }

    pub fn previous_action(&mut self) {
        self.selected_action_index = (self.selected_action_index + 6) % 7;
    }

    pub fn descend(&mut self) -> bool {
        let current_node = self.current_node();
        if current_node.nodes[self.selected_action_index].is_some() {
            self.path_indices.push(self.selected_action_index);
            self.selected_action_index = 0;
            true
        } else {
            false
        }
    }

    pub fn ascend(&mut self) -> bool {
        if let Some(last_action_index) = self.path_indices.pop() {
            self.selected_action_index = last_action_index;
            true
        } else {
            false
        }
    }
}

pub fn run_viewer(tree: MCTree) -> io::Result<()> {
    let mut stdout = io::stdout();
    enable_raw_mode()?;
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut state = TreeViewerState::new(tree);
    let res = run_app(&mut terminal, &mut state);

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    )?;
    terminal.show_cursor()?;

    res
}

fn run_app(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TreeViewerState,
) -> io::Result<()> {
    loop {
        terminal.draw(|f| mcts_ui(f, state))?;

        if let Event::Key(key) = event::read()? {
            if key.kind == event::KeyEventKind::Press {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => {
                        break;
                    }
                    KeyCode::Down | KeyCode::Char('j') => state.next_action(),
                    KeyCode::Up | KeyCode::Char('k') => state.previous_action(),
                    KeyCode::Left | KeyCode::Backspace | KeyCode::Char('h') => {
                        state.ascend();
                    }
                    KeyCode::Right | KeyCode::Enter | KeyCode::Char('l') => {
                        state.descend();
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

pub fn mcts_ui(frame: &mut Frame, state: &mut TreeViewerState) {
    let main_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(0),
            Constraint::Length(1),
        ])
        .split(frame.area());

    let content_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(35), Constraint::Percentage(65)])
        .split(main_chunks[1]);

    let details_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5),
            Constraint::Length(12),
            Constraint::Min(0),
        ])
        .split(content_chunks[1]);

    draw_title(frame, main_chunks[0]);
    draw_tree_view(frame, content_chunks[0], state);
    draw_board_view(frame, details_chunks[1], state.current_node().state.clone());
    draw_general_stats(frame, details_chunks[0], state);
    draw_stats_table(frame, details_chunks[2], state);
    draw_footer(frame, main_chunks[2]);
}

fn draw_title(frame: &mut Frame, area: Rect) {
    let title = Paragraph::new("AlphaZero MCTS Explorer")
        .style(Style::new().bold().fg(Color::LightCyan))
        .alignment(Alignment::Center);
    frame.render_widget(title, area);
}

fn draw_footer(frame: &mut Frame, area: Rect) {
    let help_text = "Use ↑/↓/j/k to select, →/l/Enter to descend, ←/h/Backspace to ascend, 'q' to quit.";
    let footer = Paragraph::new(help_text)
        .style(Style::new().fg(Color::DarkGray))
        .alignment(Alignment::Center);
    frame.render_widget(footer, area);
}

fn draw_tree_view(frame: &mut Frame, area: Rect, state: &TreeViewerState) {
    let mut items = Vec::new();
    
    let mut path_nodes: Vec<&MCTree> = Vec::with_capacity(state.path_indices.len() + 1);
    let mut current_node_for_path = &state.tree;
    path_nodes.push(current_node_for_path);
    for &index in &state.path_indices {
        current_node_for_path = current_node_for_path.nodes[index].as_ref().unwrap();
        path_nodes.push(current_node_for_path);
    }
    
    let current_depth = path_nodes.len() - 1;

    for (depth, node) in path_nodes.iter().enumerate() {
        let is_last_node_in_path = depth == current_depth;
        let indent = "  ".repeat(depth);

        if is_last_node_in_path {
            items.push(ListItem::new(Line::from(format!("{}▶ Current Node", indent))));
            for i in 0..7 {
                let is_selected = i == state.selected_action_index;
                let child_exists = node.nodes[i].is_some();
                let prefix = if child_exists { "├─" } else { "├·" };
                let item_style = if is_selected {
                    Style::new().bg(Color::Blue).fg(Color::White)
                } else {
                    Style::default()
                };
                items.push(ListItem::new(Line::from(vec![
                    Span::raw(format!("{}  {}", indent, prefix)),
                    Span::styled(format!(" Move {}", i), item_style),
                ])));
            }
        } else {
            items.push(ListItem::new(Line::from(format!("{}▼ Node", indent))));
        }
    }

    let list = List::new(items).block(
        Block::default()
            .title("Tree Structure")
            .borders(Borders::ALL),
    );
    frame.render_widget(list, area);
}

fn draw_board_view(frame: &mut Frame, area: Rect, game_state: Connect4) {
    let board_text = game_state.to_string();
    let paragraph = Paragraph::new(board_text)
        .block(Block::default().title("Board State").borders(Borders::ALL))
        .alignment(Alignment::Center);
    frame.render_widget(paragraph, area);
}

fn draw_general_stats(frame: &mut Frame, area: Rect, state: &TreeViewerState) {
    let node = state.current_node();
    let depth = state.path_indices.len();
    let total_visits = node.visits.iter().sum::<f32>();

    let player_str = format!("{}", if node.state.get_turn() > 0.0 { "P1 (X)" } else { "P2 (O)" });

    let bold_style = Style::default().bold();

    let text = vec![
        Line::from(vec![
            Span::styled("Depth: ", bold_style),
            Span::raw(format!("{}", depth)),
        ]),
        Line::from(vec![
            Span::styled("Total Visits: ", bold_style),
            Span::raw(format!("{:.0}", total_visits)),
        ]),
        Line::from(vec![
            Span::styled("Player to Move: ", bold_style),
            Span::raw(player_str),
        ]),
    ];

    let paragraph = Paragraph::new(text)
        .block(Block::default().title("Node Statistics").borders(Borders::ALL))
        .style(Style::default().fg(Color::White))
        .alignment(Alignment::Left)
        .wrap(Wrap { trim: true });

    frame.render_widget(paragraph, area);
}

fn draw_stats_table(frame: &mut Frame, area: Rect, state: &TreeViewerState) {
    let node = state.current_node();
    let selected_style = Style::default().add_modifier(Modifier::REVERSED);
    
    let header_cells = ["Move", "Visits", "Q-Value", "P-Value", "U-Value", "Max Depth", "Select Val"]
        .iter()
        .map(|h| Cell::from(*h).style(Style::default().fg(Color::Yellow)));
    
    let header = Row::new(header_cells)
        .style(Style::new().bg(Color::DarkGray))
        .height(1)
        .top_margin(1)
        .bottom_margin(1);

    let total_visits = node.visits.iter().sum::<f32>() + 1.0;
    let sqrt_total_visits = if total_visits > 0.0 { total_visits.sqrt() } else { 0.0 };

    let rows = (0..7).map(|i| {
        let q_value = if node.visits[i] > 0.0 { node.scores[i] / node.visits[i] } else { 0.0 };
        let n_value = node.visits[i];
        let p_value = node.policy[i];
        let is_legal = node.moves.contains(&i);

        let u_value = if is_legal && n_value >= 0.0 {
            C_PUCT * p_value * sqrt_total_visits / (1.0 + n_value)
        } else {
            0.0
        };

        let max_depth = if let Some(child_node) = node.nodes[i].as_ref() {
            child_node.max_subtree_depth()
        } else {
            0
        };

        let selection_value = if is_legal { q_value + u_value } else { f32::NEG_INFINITY };
        let move_marker = if !is_legal { "x" } else if node.nodes[i].is_some() { "*" } else { " " };

        let data = [
            format!("{} {}", move_marker, i),
            format!("{:.1}", n_value),
            format!("{:.4}", q_value),
            format!("{:.4}", p_value),
            format!("{:.4}", u_value),
            format!("{}", max_depth),
            format!("{:.4}", selection_value),
        ];
        Row::new(data)
    });

    let table = Table::new(
        rows,
        [
            Constraint::Percentage(10), // Move
            Constraint::Percentage(15), // Visits
            Constraint::Percentage(15), // Q-Value
            Constraint::Percentage(15), // P-Value
            Constraint::Percentage(15), // U-Value
            Constraint::Percentage(15), // Max Depth
            Constraint::Percentage(15), // Select Val
        ],
    )
    .header(header)
    .block(Block::default().borders(Borders::ALL).title("Action Statistics (*: expanded, x: illegal)"))
    .row_highlight_style(selected_style)
    .highlight_symbol(">> ");

    let mut table_state = TableState::default();
    table_state.select(Some(state.selected_action_index));

    frame.render_stateful_widget(table, area, &mut table_state);
}