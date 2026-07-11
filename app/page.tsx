const capabilities = [
  ["01", "Read the motion", "Uses SoccerKicks 3D pose outputs from a recorded penalty kick. No pose-estimation claim: the project parses the dataset's supplied annotations."],
  ["02", "Retarget to G1", "Maps the reference motion into a Unitree G1 joint-control trajectory, preserving the signature swing, arm movement, and trunk rotation."],
  ["03", "Tune on MI300X", "Uses PyTorch/ROCm batched refinement on AMD MI300X to improve the trajectory, with scoring-tune optimization as the focused next pass."],
  ["04", "Verify in physics", "Replays the result in MuJoCo with a real ball, goal geometry, and grass-like rolling friction. The simulation is the final arbiter."],
];

export default function Home() {
  return (
    <main>
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="wordmark" href="#top">MESSI<span>.</span></a>
        <div className="nav-links"><a href="#research">Research</a><a href="#capabilities">Capabilities</a><a href="#roadmap">Roadmap</a></div>
        <a className="nav-badge" href="#evidence">AMD Developer Hackathon <b>ACT II</b></a>
      </nav>

      <section className="hero shell" id="top">
        <div className="hero-copy">
          <p className="eyebrow"><i />Embodied motion research / 2026</p>
          <h1>Teach a humanoid<br />to <em>find the net.</em></h1>
          <p className="lede">MESSI turns a recorded soccer penalty into a G1 humanoid skill, then tunes and verifies the kick in real MuJoCo physics on AMD compute.</p>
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

      <section className="proof-bar"><div className="shell proof-grid"><p>ONE RECORDED<br /><strong>PENALTY KICK</strong></p><p>ONE HUMANOID<br /><strong>G1 EXECUTION</strong></p><p>ONE QUESTION<br /><strong>DOES IT SCORE?</strong></p><p className="proof-note">A narrow, testable bridge from sports video to embodied skill.</p></div></section>

      <section className="research shell" id="research">
        <div className="section-kicker">01 / THE THESIS</div>
        <div className="thesis"><h2>Motion is a <em>language.</em><br />Robots should speak it.</h2><p>Sports footage contains an enormous, underused library of human expertise. MESSI is a precise first step: translate one meaningful athletic action into a reproducible robot behavior, without pretending the hard parts are solved.</p></div>
        <div className="principles"><div><span>01</span><h3>Constrained by design</h3><p>Penalty kicks only. A stationary ball. One success metric. Focus makes the demo credible.</p></div><div><span>02</span><h3>GPU work that matters</h3><p>MI300X is used for PyTorch/ROCm trajectory refinement and the planned scoring objective, not decoration.</p></div><div><span>03</span><h3>Physics over proxies</h3><p>A kick only counts when the ball crosses the line between the posts in MuJoCo.</p></div></div>
      </section>

      <section className="capability-section" id="capabilities"><div className="shell"><div className="section-heading"><p className="section-kicker">02 / CAPABILITIES</p><h2>A complete loop,<br /><em>not a magic trick.</em></h2></div><div className="capability-list">{capabilities.map(([number, title, detail]) => <article className="capability" key={number}><span>{number}</span><h3>{title}</h3><p>{detail}</p><b>↗</b></article>)}</div></div></section>

      <section className="evidence shell" id="evidence"><div className="section-kicker">03 / LIVE ARTIFACT</div><div className="evidence-layout"><div><h2>See the control<br />trajectory <em>move.</em></h2><p>The refined SoccerKicks-derived trajectory replayed against the G1 model. This is an execution artifact, not a concept render.</p><ul><li>Source: SoccerKicks penalty motion</li><li>Robot: Unitree G1 in MuJoCo</li><li>Refinement: PyTorch / ROCm-ready</li></ul></div><div className="video-wrap"><video controls muted playsInline preload="metadata" poster="/soccer-scene.png"><source src="/refined-penalty.mp4" type="video/mp4" />Your browser does not support video playback.</video><div className="video-caption"><span>REPLAY / REFINED TRAJECTORY</span><span>00:00</span></div></div></div></section>

      <section className="roadmap shell" id="roadmap"><p className="section-kicker">04 / DELIBERATE FRONTIER</p><div className="roadmap-grid"><h2>What comes<br /><em>after the goal?</em></h2><div><p>The core project remains one GPU-tuned penalty kick that scores in real physics. These are explicit extensions, not present-tense promises.</p><div className="future-tags"><span>More reference clips</span><span>Multi-target aiming</span><span>Static goalkeeper</span><span>Residual policy</span><span>Sim-to-real research</span></div></div></div></section>

      <footer><div className="shell footer-inner"><a className="wordmark" href="#top">MESSI<span>.</span></a><p>Motion Estimation for Soccer Skill Imitation<br />Built for AMD Developer Hackathon: ACT II</p><a href="#top">Back to top ↑</a></div></footer>
    </main>
  );
}
