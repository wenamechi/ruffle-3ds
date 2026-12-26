//! Per-game button mapping: `game.keys` next to `game.swf`, one `button=key`
//! per line, for example `a=s` or `start=p`.
use ruffle_core::events::{GamepadButton, KeyCode};
use std::collections::HashMap;

pub fn mapping(overrides: &str) -> HashMap<GamepadButton, KeyCode> {
    let mut map = HashMap::from([
        (GamepadButton::South, KeyCode::ENTER),
        (GamepadButton::East, KeyCode::ESCAPE),
        (GamepadButton::North, KeyCode::X),
        (GamepadButton::West, KeyCode::Y),
        (GamepadButton::LeftTrigger, KeyCode::SHIFT),
        (GamepadButton::RightTrigger, KeyCode::CONTROL),
        (GamepadButton::Start, KeyCode::ENTER),
        (GamepadButton::Select, KeyCode::ESCAPE),
        (GamepadButton::DPadUp, KeyCode::UP),
        (GamepadButton::DPadDown, KeyCode::DOWN),
        (GamepadButton::DPadLeft, KeyCode::LEFT),
        (GamepadButton::DPadRight, KeyCode::RIGHT),
    ]);
    for line in overrides.lines() {
        let Some((button, key)) = line.split_once('=') else {
            continue;
        };
        let button = match button.trim().to_ascii_lowercase().as_str() {
            "a" => GamepadButton::South,
            "b" => GamepadButton::East,
            "x" => GamepadButton::North,
            "y" => GamepadButton::West,
            "l" => GamepadButton::LeftTrigger,
            "r" => GamepadButton::RightTrigger,
            "start" => GamepadButton::Start,
            _ => continue,
        };
        let key = key.trim().to_ascii_uppercase();
        let code = match key.as_str() {
            "ENTER" => KeyCode::ENTER,
            "ESC" => KeyCode::ESCAPE,
            "SHIFT" => KeyCode::SHIFT,
            "CONTROL" => KeyCode::CONTROL,
            "SPACE" => KeyCode::from_code(32),
            _ => match key.as_bytes() {
                [c] if c.is_ascii_alphanumeric() => KeyCode::from_code(u32::from(*c)),
                _ => continue,
            },
        };
        map.insert(button, code);
    }
    map
}
