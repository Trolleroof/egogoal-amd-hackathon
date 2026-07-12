import GoalieLab from "./goalie-lab";

const capabilities = [
  ["01", "Read the motion", "Uses SoccerKicks 3D pose outputs from a recorded penalty kick. No pose-estimation claim: the project parses the dataset's supplied annotations."],
  ["02", "Retarget to G1", "Maps the reference motion into a Unitree G1 joint-control trajectory, preserving the signature swing, arm movement, and trunk rotation."],
  ["03", "Tune on MI300X", "Uses PyTorch/ROCm batched refinement on AMD MI300X to improve the trajectory, with scoring-tune optimization as the next concrete step."],
  ["04", "Verify in physics", "Replays the result in MuJoCo with a real ball, goal geometry, and grass-like rolling friction. The simulation is the final arbiter."],
];

export default function Home() {
  return (
    <main>
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="wordmark" href="#top">MESSI<span>.</span></a>
        <div className="nav-links"><a href="#research">Research</a><a href="#capabilities">Capabilities</a><a href="#goalie-lab">Goalie Lab</a></div>
        <a className="nav-badge" href="#evidence">G1 Penalty Kick <b>MI300X</b></a>
      </nav>

      <section className="hero shell" id="top">
        <div className="hero-copy">
          <p className="eyebrow"><i />Embodied motion research / 2026</p>
          <h1>Teach a humanoid<br />to <em>find the net.</em></h1>
          <p className="lede">We started with a simple question: can one recorded penalty kick become one believable robot skill? MESSI takes that clip, retargets it to G1, and checks the result in MuJoCo before claiming anything more.</p>
          <div className="hero-actions"><a className="button button-dark" href="#evidence">Watch the replay <span>↓</span></a><a className="text-link" href="#research">Read the research <span>↘</span></a></div>
        </div>
        <div className="hero-visual" aria-label="Stylized soccer pitch showing a G1 robot and scoring trajectory">
          <div className="field-lines"><div className="center-circle" /><div className="goal-box" /></div>
          <div className="path path-one" /><div className="path path-two" /><div className="ball" />
          <div className="robot"><div className="robot-head" /><div className="robot-body" /><div className="robot-arm left" /><div className="robot-arm right" /><div className="robot-leg left" /><div className="robot-leg right" /></div>
          <div className="visual-label label-top">G1 / 29 DOF</div><div className="visual-label label-bottom">TARGET: GOAL LINE</div>
          <div className="stamp">MI300X<br /><small>ROCm</small></div>
        </div>
      </section>

      <section className="proof-bar"><div className="shell proof-grid"><p>ONE RECORDED<br /><strong>PENALTY KICK</strong></p><p>ONE HUMANOID<br /><strong>G1 EXECUTION</strong></p><p>ONE QUESTION<br /><strong>DOES IT SCORE?</strong></p><p className="proof-note">A narrow test from sports footage to robot behavior.</p></div></section>

      <section className="research shell" id="research">
        <div className="section-kicker">01 / THE THESIS</div>
        <div className="thesis"><h2>Start small.<br />Make it <em>real.</em></h2><p>Sports video captures timing, balance, and follow-through that are hard to script by hand. Our approach is deliberately narrow: take one meaningful action, preserve its character through retargeting, and judge it by what happens to the ball in physics.</p></div>
        <div className="principles"><div><span>01</span><h3>Why this task</h3><p>A penalty kick is compact, legible, and easy to score. One motion, one ball, one outcome.</p></div><div><span>02</span><h3>How we approached it</h3><p>Use the dataset's supplied pose, map it onto G1, then refine the trajectory on MI300X instead of inventing motion from scratch.</p></div><div><span>03</span><h3>What counts as success</h3><p>No proxy metrics. The kick only works if the ball crosses the line in MuJoCo.</p></div></div>
      </section>

      <section className="capability-section" id="capabilities"><div className="shell"><div className="section-heading"><p className="section-kicker">02 / PIPELINE</p><h2>From source clip<br /><em>to replay.</em></h2></div><div className="capability-list">{capabilities.map(([number, title, detail]) => <article className="capability" key={number}><span>{number}</span><h3>{title}</h3><p>{detail}</p><b>↗</b></article>)}</div></div></section>

      <section className="evidence shell" id="evidence"><div className="section-kicker">03 / EVIDENCE</div><div className="evidence-layout"><div><h2>See the retargeted<br />kick <em>run.</em></h2><p>The current replay shows the SoccerKicks-derived control trajectory on the G1 model. It is a real execution artifact from the pipeline, not a concept render or storyboard.</p><ul><li>Source: SoccerKicks penalty motion</li><li>Robot: Unitree G1 in MuJoCo</li><li>Refinement: PyTorch / ROCm-ready</li></ul></div><div className="video-wrap"><video controls muted playsInline preload="metadata" poster="/soccer-scene.png"><source src="/refined-penalty.mp4" type="video/mp4" />Your browser does not support video playback.</video><div className="video-caption"><span>REPLAY / REFINED TRAJECTORY</span><span>00:00</span></div></div></div></section>

      <GoalieLab />

      <section className="roadmap shell" id="roadmap"><p className="section-kicker">05 / NEXT STEPS</p><div className="roadmap-grid"><h2>What comes<br /><em>next.</em></h2><div><p>The main job is still the same: get one penalty kick to score reliably in physics. Everything here is a follow-on once that result is solid.</p><div className="future-tags"><span>More reference clips</span><span>Continuous aim tuning</span><span>Moving goalkeeper</span><span>Residual policy</span><span>Sim-to-real research</span></div></div></div></section>

      <footer><div className="shell footer-inner"><a className="wordmark" href="#top">MESSI<span>.</span></a><p>Motion Estimation for Soccer Skill Imitation<br />SoccerKicks to G1 in MuJoCo</p><a href="#top">Back to top ↑</a></div></footer>
    </main>
  );
}
