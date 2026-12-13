//! Hoshi, a five-lane game. Move one lane per beat and catch falling stars.
//!
//!     cargo run --example gameplay
//!     cargo run --example gameplay -- --play
//!     cargo run --example gameplay -- --png hoshi.png
//!
//! Browser and terminal hosts share the simulation in `komyo::hoshi`.

use anyhow::{Context, Result, bail};
use komyo::hoshi::Hoshi;
use std::{io::Write, time::Duration};

const REPLAY: [i16; 12] = [1, 1, -1, -1, -1, 0, 1, 0, 1, 0, -1, -1];

fn read_move(game: &Hoshi) -> Result<i16> {
    let line = |x: i16, mark: char| {
        (-2..=2)
            .map(|lane| if lane == x { mark } else { '·' })
            .collect::<String>()
    };
    for &lane in game.upcoming().iter().take(4).rev() {
        println!("  {}", line(lane, '◇'));
    }
    println!("  {}", line(game.lane(), '▲'));
    loop {
        print!("Left [a], stay [Enter], right [d] > ");
        std::io::stdout().flush()?;
        let mut input = String::new();
        if std::io::stdin().read_line(&mut input)? == 0 {
            bail!("input ended before the last beat");
        }
        match input.trim() {
            "a" => return Ok(-1),
            "" => return Ok(0),
            "d" => return Ok(1),
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let mut play = false;
    let mut output = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--play" => play = true,
            "--png" => output = Some(args.next().context("missing PNG path")?),
            _ => bail!("expected --play or --png <path>"),
        }
    }
    println!("Hoshi · Catch the lowest star each beat");
    let mut game = Hoshi::new()?;
    for (beat, auto) in REPLAY.into_iter().enumerate() {
        let direction = if play { read_move(&game)? } else { auto };
        game.steer(direction);
        let previous = game.caught();
        while game.beat() == beat {
            game.frame(Duration::from_millis(16))?;
            // Read a frame during beat two without changing input or timing.
            if beat == 1
                && game.tick() == 5
                && let Some(path) = output.take()
            {
                #[cfg(not(target_arch = "wasm32"))]
                komyo::render::save_png(
                    game.scene().clone(),
                    game.camera(),
                    [720, 720],
                    std::path::Path::new(&path),
                )?;
                #[cfg(target_arch = "wasm32")]
                bail!("cannot save {path} in a browser");
            }
        }
        let result = if game.caught() > previous {
            "caught"
        } else {
            "missed"
        };
        println!(
            "Beat {:2}  {result}  {}/{}",
            beat + 1,
            game.caught(),
            beat + 1
        );
    }
    game.scene().validate()?;
    if !play {
        println!("Replay complete. Try your own route with --play.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_survives_different_frame_rates() -> Result<()> {
        for millis in [7, 16, 20] {
            let mut game = Hoshi::new()?;
            let layout = game.scene().instances.clone();
            for (beat, direction) in REPLAY.into_iter().enumerate() {
                game.steer(direction);
                while game.beat() == beat {
                    game.frame(Duration::from_millis(millis))?;
                    assert_eq!(game.scene().instances.len(), layout.len());
                    for (live, rest) in game.scene().instances.iter().zip(&layout) {
                        assert_eq!(
                            (live.material, live.geometry),
                            (rest.material, rest.geometry)
                        );
                    }
                    game.scene().validate()?;
                }
            }
            assert_eq!(game.caught(), 9);
            assert_eq!(game.lane(), -1);
        }
        Ok(())
    }
}
