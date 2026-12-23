export default function About() {
  return (
    <div className="wrap" style={{ padding: '40px 24px', display: 'flex', flexDirection: 'column', gap: 24, maxWidth: 900 }}>
      <div className="section-head">
        <span className="eyebrow">About</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Why LunarPilot</h1>
        <p>Controllers trained in one world fail in another. LunarPilot asks a practical question: rather than hoping randomisation covers every case, can an agent's own failures — found automatically — be used to make it robust, and can a lightweight router pick the right specialist when conditions change?</p>
      </div>
      <div className="panel"><h3>Architecture</h3><p style={{ marginTop: 8 }}>A Python research package (environments, agents, evaluation, failure search, curricula, routing) drives a self-managing experiment graph on Georgia Tech's PACE ICE cluster: a file-based task queue, packing workers inside Slurm allocations, and a controller job that plans dependent experiments from completed results, scales workers within account limits, and checkpoints every task before its walltime. This static site renders recorded benchmark trajectories with original artwork.</p></div>
      <div className="panel"><h3>Stack</h3><p style={{ marginTop: 8 }}>PyTorch · Gymnasium + Box2D · Stable-Baselines3 · Optuna · CMA · scikit-learn · ONNX · Slurm · React · TypeScript · Vite · D3 · Canvas 2D · GitHub Pages.</p></div>
      <div className="panel"><h3>Author</h3><p style={{ marginTop: 8 }}>Arihanth Jayavijayan · Georgia Institute of Technology · <a href="https://github.com/arihanth26">github.com/arihanth26</a></p>
        <p className="note" style={{ marginTop: 10 }}>Experiments were run on the PACE ICE instructional cluster at Georgia Tech. Presentation was inspired by the clarity of Julian Kappler's lunar-lander project; all code, artwork, data and text here are original.</p></div>
    </div>
  )
}
