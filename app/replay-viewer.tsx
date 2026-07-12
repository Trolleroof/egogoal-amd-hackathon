"use client";

import { useState } from "react";

const angles = [
  ["overview", "Overview", "/media/neutral-overview.mp4"],
  ["kick", "Kick cam", "/media/neutral-kick.mp4"],
  ["goal", "Goal cam", "/media/neutral-goal.mp4"],
  ["side", "Side profile", "/media/neutral-side.mp4"],
] as const;

export default function ReplayViewer() {
  const [active, setActive] = useState(0);
  const [, label, src] = angles[active];

  return (
    <div className="video-wrap">
      <div className="angle-switcher" aria-label="Choose replay camera angle">
        {angles.map(([key, name], index) => (
          <button className={active === index ? "is-active" : undefined} key={key} type="button" aria-pressed={active === index} onClick={() => setActive(index)}>
            {name}
          </button>
        ))}
      </div>
      <video key={src} controls muted playsInline autoPlay preload="metadata" poster="/kick-contact.jpg">
        <source src={src} type="video/mp4" />
        Your browser does not support video playback.
      </video>
      <div className="video-caption"><span>REPLAY / {label.toUpperCase()}</span><span>NEUTRAL → KICK → RECOVERY</span></div>
    </div>
  );
}
