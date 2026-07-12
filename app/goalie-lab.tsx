"use client";

import { useRef, useState } from "react";

type Replay = {
  goalie_x: number;
  video_url?: string;
  selected: {
    shot: string;
    lane_x: number;
    power: number;
    tempo: number;
    scored: boolean;
    crossing_point: [number, number] | null;
    max_ball_speed: number;
  };
};

const LIMIT = 1.58;

export default function GoalieLab() {
  const field = useRef<HTMLDivElement>(null);
  const [goalieX, setGoalieX] = useState(0);
  const [running, setRunning] = useState(false);
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState("");
  const goaliePercent = ((goalieX + LIMIT) / (LIMIT * 2)) * 100;

  const placeFromPointer = (clientX: number) => {
    const rect = field.current?.getBoundingClientRect();
    if (!rect) return;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    setGoalieX(Number((((ratio * 2 - 1) * LIMIT)).toFixed(2)));
    setReplay(null);
  };

  const runReplay = async () => {
    setRunning(true);
    setError("");
    setReplay(null);
    try {
      const response = await fetch("/api/goalie-replay", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goalieX }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error ?? "CPU replay failed");
      setReplay(payload);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "CPU replay failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <section className="goalie-lab" id="goalie-lab">
      <div className="shell goalie-lab-inner">
        <div className="goalie-intro">
          <p className="section-kicker">04 / INTERACTIVE PHYSICS</p>
          <h2>Place the keeper.<br /><em>Find the lane.</em></h2>
          <p>Drag the keeper anywhere across the goal. Each replay samples an open lane, then varies the human-derived G1 swing’s power, tempo, and angle before checking it in MuJoCo.</p>
          <div className="goalie-readout"><span>KEEPER X</span><strong>{goalieX.toFixed(2)} m</strong></div>
          <label className="goalie-range-label" htmlFor="goalie-x">Fine position</label>
          <input id="goalie-x" className="goalie-range" type="range" min={-LIMIT} max={LIMIT} step="0.01" value={goalieX} onChange={(event) => { setGoalieX(Number(event.target.value)); setReplay(null); }} />
          <button className="run-replay" type="button" onClick={runReplay} disabled={running}>{running ? "Running CPU replay…" : "Run physical replay →"}</button>
          <p className="goalie-note">Static keeper · live CPU candidate search · local MuJoCo verification</p>
        </div>

        <div className="goalie-stage" aria-label="Interactive goal: drag the orange keeper left or right">
          <div className="goalie-stage-top"><span>GOAL MOUTH / 3.66 M</span><span>DRAG THE KEEPER</span></div>
          {replay?.video_url ? <video className="goalie-sim-video" autoPlay controls muted playsInline src={replay.video_url} /> : <div
            className="goalie-field"
            ref={field}
            onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); placeFromPointer(event.clientX); }}
            onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) placeFromPointer(event.clientX); }}
          >
            <div className="goal-frame"><i /><i /><b /></div>
            <div className="shot-line" style={{ width: `${Math.max(27, 51 - goalieX * 11)}%` }} />
            <div className="shot-ball" />
            <div className="goalie-marker" style={{ left: `${goaliePercent}%` }}><i /><b /><span /><span /></div>
            <div className="goalie-shadow" style={{ left: `${goaliePercent}%` }} />
          </div>}
          <div className="goalie-stage-bottom"><span>-1.58 m</span><b>GOALIE: {goalieX.toFixed(2)} M</b><span>+1.58 m</span></div>
          <div className={`replay-result ${replay ? "visible" : ""}`} aria-live="polite">
            {error ? <span className="result-error">{error}</span> : replay ? <><span>{replay.selected.scored ? "GOAL / VERIFIED" : "SAVED / VERIFIED"}</span><strong>LANE {replay.selected.lane_x.toFixed(2)} M · {replay.selected.shot.toUpperCase()} BASE</strong><small>power {replay.selected.power.toFixed(2)} · tempo {replay.selected.tempo.toFixed(2)} · ball {replay.selected.max_ball_speed.toFixed(1)} m/s</small></> : <span>PLACE KEEPER, THEN RUN REPLAY</span>}
          </div>
        </div>
      </div>
    </section>
  );
}
