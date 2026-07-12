import type { Metadata } from "next";
import Link from "next/link";

import GoalieLab from "../goalie-lab";

export const metadata: Metadata = {
  title: "Goalie Lab | MESSI",
  description: "Run your own penalty trials against the learned G1 kick — real MuJoCo physics compiled to WASM, live in the browser.",
};

export default function LabPage() {
  return (
    <main className="lab-page">
      <nav className="nav shell" aria-label="Primary navigation">
        <Link className="wordmark" href="/">MESSI<span>.</span></Link>
        <div className="nav-links"><Link href="/">← Back to research</Link></div>
        <span className="nav-badge">MuJoCo <b>RENDER</b></span>
      </nav>

      <GoalieLab />

      <footer className="lab-footer">
        <div className="shell footer-inner">
          <Link className="wordmark" href="/">MESSI<span>.</span></Link>
          <p>Every trial is a real MuJoCo rollout — the same model, timestep, and contacts as the training pipeline.</p>
          <Link href="/">Back to the research ↑</Link>
        </div>
      </footer>
    </main>
  );
}
