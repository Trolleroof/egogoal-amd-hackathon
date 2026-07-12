import Link from "next/link";
import ReplayViewer from "./replay-viewer";

const capabilities = [
  ["01", "Read the motion", "Uses SoccerKicks 3D pose outputs from a recorded penalty kick. No pose-estimation claim: the project parses the dataset's supplied annotations."],
  ["02", "Retarget to G1", "Maps the reference motion into a Unitree G1 joint-control trajectory, preserving the signature swing, arm movement, and trunk rotation."],
  ["03", "Tune on MI300X", "Uses PyTorch/ROCm batched refinement on AMD MI300X to improve the trajectory, with scoring-tune optimization as the next concrete step."],
  ["04", "Verify in physics", "Replays the result in MuJoCo with a real ball, goal geometry, and grass-like rolling friction. The simulation is the final arbiter."],
];

const constraints = [
  ["01", "Bodies do not match", "A human pose sequence cannot be copied joint-for-joint onto G1. Link lengths, joint limits, and contact geometry change the motion."],
  ["02", "Motors have limits", "A human strike says nothing about actuator saturation or how much impulse reaches the ball once the robot meets the ground."],
  ["03", "Physics decides", "Grass-like rolling friction removes the easy answer: a kick must carry the ball through the goal mouth, not merely make contact."],
];

const applications = [
  ["SPORTS TRAINING", "Compare a reference action with a robot execution inside the same legible task."],
  ["VIDEO-TO-SKILL", "A compact testbed for turning annotated demonstrations into controllable embodied behavior."],
  ["ROBOTICS RESEARCH", "A reproducible place to study retargeting, contact, and trajectory refinement together."],
];

export default function Home() {
  return (
    <main>
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="wordmark" href="#top">MESSI<span>.</span></a>
        <div className="nav-links"><a href="#research">Research</a><a href="#method">Method</a><a href="#vision">Vision</a><Link className="nav-lab-link" href="/lab">Try Goalie Lab →</Link></div>
        <a className="nav-badge" href="#evidence">G1 Penalty Kick <b>MI300X</b></a>
      </nav>

      <section className="hero shell" id="top">
        <div className="hero-copy">
          <p className="eyebrow"><i />Embodied motion research / 2026</p>
          <h1>Teach a humanoid<br />to <em>find the net.</em></h1>
          <p className="lede">We started with a simple question: can one recorded penalty kick become one believable robot skill? MESSI takes that clip, retargets it to G1, and checks the result in MuJoCo before claiming anything more.</p>
          <div className="hero-actions"><Link className="button button-lab" href="/lab">Experiment in the Goalie Lab <span>→</span></Link><a className="text-link" href="#evidence">Watch the replay <span>↓</span></a></div>
        </div>
        <div className="hero-visual" aria-label="Stylized soccer pitch showing a G1 robot and scoring trajectory">
          <div className="field-lines"><div className="center-circle" /><div className="goal-box" /></div>
          <div className="path path-one" /><div className="path path-two" /><div className="ball" />
          <div className="robot"><div className="robot-head" /><div className="robot-body" /><div className="robot-arm left" /><div className="robot-arm right" /><div className="robot-leg left" /><div className="robot-leg right" /></div>
          <div className="visual-label label-top">G1 / 29 DOF</div><div className="visual-label label-bottom">TARGET: GOAL LINE</div>
          <div className="stamp">MI300X<br /><small>ROCm</small></div>
        </div>
      </section>

      <section className="research shell" id="research">
        <div className="section-kicker">01 / THE THESIS</div>
        <div className="thesis"><h2>Start small.<br />Make it <em>real.</em></h2><p>Sports video captures timing, balance, and follow-through that are hard to script by hand. Our approach is deliberately narrow: take one meaningful action, preserve its character through retargeting, and judge it by what happens to the ball in physics.</p></div>
        <div className="principles"><div><span>01</span><h3>Why this task</h3><p>A penalty kick is compact, legible, and easy to score. One motion, one ball, one outcome.</p></div><div><span>02</span><h3>How we approached it</h3><p>Use the dataset's supplied pose, map it onto G1, then refine the trajectory on MI300X instead of inventing motion from scratch.</p></div><div><span>03</span><h3>What counts as success</h3><p>No proxy metrics. The kick only works if the ball crosses the line in MuJoCo.</p></div></div>
      </section>

      <section className="constraint-section" id="method">
        <div className="shell">
          <div className="constraint-heading"><p className="section-kicker">02 / THE DYNAMICS GAP</p><p>Video is a useful reference. It is not a control policy.</p></div>
          <div className="constraint-grid">{constraints.map(([number, title, detail]) => <article key={number}><span>{number}</span><h3>{title}</h3><p>{detail}</p></article>)}</div>
        </div>
      </section>

      <section className="capability-section" id="capabilities"><div className="shell"><div className="section-heading"><p className="section-kicker">03 / PIPELINE</p><h2>From source clip<br /><em>to replay.</em></h2></div><div className="capability-list">{capabilities.map(([number, title, detail]) => <article className="capability" key={number}><span>{number}</span><h3>{title}</h3><p>{detail}</p><b>↗</b></article>)}</div></div></section>

      <section className="amd-section"><div className="shell amd-layout"><div><p className="section-kicker">04 / AMD IN THE LOOP</p><h2>Use acceleration<br />where the search<br /><em>actually is.</em></h2></div><div className="amd-copy"><p>Before settling on the shipped Lab path, we explored using AI acceleration where the loop is expensive: batching power, aim, timing, and yaw candidates in PyTorch/ROCm, then replaying the best shot in full MuJoCo physics.</p><div className="amd-steps"><span>POSE SOURCE<br /><b>SOCCERKICKS</b></span><i>→</i><span>AI SEARCH<br /><b>ROCm / MI300X</b></span><i>→</i><span>FINAL CHECK<br /><b>MUJOCO</b></span></div><small>SoccerKicks supplies the pose annotations. AI-guided candidates narrow the control search. Goal-line crossing remains the acceptance test.</small></div></div></section>

      <section className="evidence shell" id="evidence"><div className="section-kicker">05 / EVIDENCE</div><div className="evidence-layout"><div><h2>See the retargeted<br />kick <em>run.</em></h2><p>Choose any camera to inspect the same latest neutral-recovery replay: G1 starts ready, strikes, then returns upright after the ball is away. It is a real MuJoCo execution artifact, not a concept render or storyboard.</p><ul><li>Source: SoccerKicks penalty motion</li><li>Robot: Unitree G1 in MuJoCo</li><li>Views: overview, contact, goal line, side</li></ul></div><ReplayViewer /></div></section>

      <section className="motion-gallery" aria-labelledby="motion-gallery-title">
        <div className="shell">
          <div className="gallery-heading"><div><p className="section-kicker">05A / MOTION PROOF</p><h2 id="motion-gallery-title">One kick.<br /><em>Four viewpoints.</em></h2></div><p>Same verified rollout, cut into the angles that make contact, flight, and recovery legible.</p></div>
          <div className="gallery-grid">
            <figure className="gallery-card gallery-card-wide"><img src="/media/neutral-overview.gif" alt="Overview GIF of G1 beginning upright, taking the penalty kick, and returning to neutral" /><figcaption><span>OVERVIEW</span><b>READY → STRIKE → RESET</b></figcaption></figure>
            <figure className="gallery-card"><img src="/media/neutral-kick.gif" alt="Kick-camera GIF showing G1 foot-to-ball contact and neutral recovery" /><figcaption><span>KICK CAM</span><b>CONTACT ARC</b></figcaption></figure>
            <figure className="gallery-card"><img src="/media/neutral-goal.gif" alt="Goal-camera GIF showing the keeper, ball flight, and G1 returning upright" /><figcaption><span>GOAL CAM</span><b>GOAL-LINE CROSSING</b></figcaption></figure>
            <figure className="gallery-card gallery-card-side"><img src="/media/neutral-side.gif" alt="Side-profile GIF showing the kick follow-through and upright recovery" /><figcaption><span>SIDE PROFILE</span><b>NEUTRAL RECOVERY</b></figcaption></figure>
          </div>
          <div className="gallery-footer"><span>REPLAY / POLICY-SELECTED</span><span>MUJOCO · G1 · 29 DOF</span></div>
        </div>
      </section>

      <section className="goalie-lab" id="goalie-lab">
        <div className="shell goalie-lab-inner">
          <div className="goalie-intro">
            <p className="section-kicker">06 / INTERACTIVE PHYSICS</p>
            <h2>Place the keeper.<br /><em>Find the lane.</em></h2>
            <p>The Goalie Lab puts you in charge of the defense. Drag the keeper across the goal mouth, then watch a learned policy pick its lane, power, and tempo — verified by a real MuJoCo rollout rendered straight from the simulator.</p>
            <div className="goalie-readout"><span>GOAL MOUTH</span><strong>3.66 m</strong></div>
            <Link className="run-replay lab-cta" href="/lab">Open the interactive Goalie Lab →</Link>
            <p className="goalie-note">Real MuJoCo physics rendered server-side. No install: move the keeper and get a fresh replay back.</p>
          </div>

          <div className="goalie-stage" aria-label="Stylized goal mouth with a sweeping keeper and shot line">
            <div className="goalie-stage-top"><span>GOAL MOUTH / 3.66 M</span><span>KEEPER SWEEP</span></div>
            <div className="goalie-field goalie-art">
              <div className="goal-frame"><i /><i /><b /></div>
              <div className="shot-line" />
              <div className="shot-ball" />
              <div className="goalie-marker"><i /><b /><span /><span /></div>
              <div className="goalie-shadow" />
            </div>
            <div className="goalie-stage-bottom"><span>-1.58 m</span><b>OPEN THE LAB TO TAKE CONTROL</b><span>+1.58 m</span></div>
          </div>
        </div>
      </section>

      <section className="vision-section shell" id="vision"><div><p className="section-kicker">07 / WHERE THIS GOES</p><h2>One kick is a<br /><em>useful unit.</em></h2></div><div className="vision-copy"><p>The narrow penalty task is the proof point, not the ceiling. If demonstration-to-physics transfer works here, it becomes a repeatable way to study many compact embodied skills.</p><div className="application-grid">{applications.map(([title, detail]) => <article key={title}><span>↗</span><h3>{title}</h3><p>{detail}</p></article>)}</div><div className="vision-next"><p>Next: expand the motion bank, tune aim continuously, add a moving goalkeeper, and test the learned skill beyond simulation.</p><div className="future-tags"><span>More reference clips</span><span>Continuous aim tuning</span><span>Moving goalkeeper</span><span>Residual policy</span><span>Sim-to-real research</span></div></div></div></section>


      <footer><div className="shell footer-inner"><a className="wordmark" href="#top">MESSI<span>.</span></a><p>Motion Estimation for Soccer Skill Imitation<br />SoccerKicks to G1 in MuJoCo</p><a href="#top">Back to top ↑</a></div></footer>
    </main>
  );
}
