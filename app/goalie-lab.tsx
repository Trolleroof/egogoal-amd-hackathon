"use client";

import { useState } from "react";

const ANGLE_LABELS: Record<string, string> = {
  overview: "OVERVIEW",
  kick: "KICK CAM",
  goal: "BEHIND GOAL",
  side: "TOUCHLINE",
  ball: "BALL TRACK",
};

type Replay = {
  goalie_x: number;
  policy: "learned" | "cpu_search";
  videos: Record<string, string>;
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
  const [goalieX, setGoalieX] = useState(0);
  const [running, setRunning] = useState(false);
  const [replay, setReplay] = useState<Replay | null>(null);
  const [angle, setAngle] = useState("side");
  const [error, setError] = useState("");

  const activeVideo = replay ? replay.videos[angle] ?? Object.values(replay.videos)[0] : null;

  const placeKeeper = (x: number) => {
    setGoalieX(x);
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
      setAngle(Object.keys(payload.videos ?? {})[0] ?? "side");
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
          <p>Slide the keeper anywhere across the goal. A tiny learned policy selects lane, power, tempo, and angle; one real MuJoCo rollout checks its choice and is rendered straight from the simulator — what you watch is the verification itself.</p>
          <div className="goalie-readout"><span>KEEPER X</span><strong>{goalieX.toFixed(2)} m</strong></div>
          <label className="goalie-range-label" htmlFor="goalie-x">Fine position</label>
          <input id="goalie-x" className="goalie-range" type="range" min={-LIMIT} max={LIMIT} step="0.01" value={goalieX} onChange={(event) => placeKeeper(Number(event.target.value))} />
          <button className="run-replay" type="button" onClick={runReplay} disabled={running}>{running ? "Simulating + rendering…" : "Run learned policy →"}</button>
          <p className="goalie-note">Each run is a fresh MuJoCo rollout rendered to video on the server — not a canned clip.</p>
        </div>

        <div className="goalie-stage" aria-label="MuJoCo replay video of the penalty kick against your keeper placement">
          <div className="goalie-stage-top"><span>GOAL MOUTH / 3.66 M</span><span>{replay ? "MUJOCO RENDER" : running ? "SIMULATING…" : "PLACE THE KEEPER"}</span></div>
          {replay ? (
            <div className="angle-tabs" role="tablist" aria-label="Camera angle">
              {Object.keys(replay.videos).map((name) => (
                <button
                  key={name}
                  type="button"
                  role="tab"
                  aria-selected={angle === name}
                  className={`angle-tab ${angle === name ? "active" : ""}`}
                  onClick={() => setAngle(name)}
                >
                  {ANGLE_LABELS[name] ?? name.toUpperCase()}
                </button>
              ))}
            </div>
          ) : null}
          <div className="replay-screen">
            {replay ? (
              <video key={activeVideo} src={activeVideo ?? undefined} autoPlay muted controls playsInline loop />
            ) : (
              <div className="replay-idle">
                {running ? (
                  <>
                    <span className="replay-spinner" aria-hidden />
                    <span>RUNNING MUJOCO ROLLOUT + RENDER…</span>
                  </>
                ) : (
                  <span>SET KEEPER X, THEN RUN THE POLICY</span>
                )}
              </div>
            )}
          </div>
          <div className="goalie-stage-bottom"><span>-1.58 m</span><b>GOALIE: {goalieX.toFixed(2)} M</b><span>+1.58 m</span></div>
          <div className={`replay-result ${replay ? "visible" : ""}`} aria-live="polite">
            {error ? <span className="result-error">{error}</span> : replay ? <><span>{replay.selected.scored ? "GOAL / VERIFIED" : "SAVED / VERIFIED"}</span><strong>{replay.policy === "learned" ? "LEARNED POLICY" : "CPU SEARCH"} · LANE {replay.selected.lane_x.toFixed(2)} M</strong><small>power {replay.selected.power.toFixed(2)} · tempo {replay.selected.tempo.toFixed(2)} · ball {replay.selected.max_ball_speed.toFixed(1)} m/s</small></> : <span>PLACE KEEPER, THEN RUN REPLAY</span>}
          </div>
        </div>
      </div>
    </section>
  );
}
