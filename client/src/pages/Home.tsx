import { useLocation } from "wouter";
import { ArrowRight, Camera, Mic, PersonStanding, Zap, Brain, Download, Play } from "lucide-react";
import { motion } from "framer-motion";

const fadeUp = {
  hidden: { opacity: 0, y: 24 },
  show: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.1, duration: 0.5, ease: "easeOut" },
  }),
};

export default function Home() {
  const [, navigate] = useLocation();

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white overflow-x-hidden">
      {/* NAV */}
      <nav className="fixed top-0 w-full z-50 border-b border-white/5 bg-[#0a0a0f]/80 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-6 flex items-center justify-between h-16">
          <div className="flex items-center gap-2.5">
            <div className="h-7 w-7 rounded-lg bg-gradient-to-br from-violet-500 to-indigo-600 flex items-center justify-center">
              <Brain className="h-4 w-4 text-white" />
            </div>
            <span className="font-semibold text-white tracking-tight">Teachable Machine</span>
          </div>
          <div className="hidden md:flex items-center gap-8 text-sm text-white/50">
            <a href="#how" className="hover:text-white transition-colors">How it works</a>
            <a href="#trainers" className="hover:text-white transition-colors">Trainers</a>
          </div>
          <button
            onClick={() => navigate("/dashboard")}
            className="px-4 py-1.5 text-sm bg-violet-600 hover:bg-violet-500 text-white rounded-full font-medium transition-colors"
          >
            Open App
          </button>
        </div>
      </nav>

      {/* HERO */}
      <section className="pt-36 pb-28 px-6 max-w-6xl mx-auto">
        <motion.div
          initial="hidden"
          animate="show"
          variants={{ show: { transition: { staggerChildren: 0.1 } } }}
          className="text-center"
        >
          <motion.div variants={fadeUp} custom={0} className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-violet-500/30 bg-violet-500/10 text-violet-400 text-xs font-medium mb-8">
            <Zap className="h-3 w-3" />
            No coding required · Runs entirely in your browser
          </motion.div>

          <motion.h1 variants={fadeUp} custom={1} className="text-5xl md:text-7xl font-bold tracking-tight leading-[1.08] mb-6">
            Train AI models
            <br />
            <span className="bg-gradient-to-r from-violet-400 via-indigo-400 to-cyan-400 bg-clip-text text-transparent">
              in seconds.
            </span>
          </motion.h1>

          <motion.p variants={fadeUp} custom={2} className="text-lg text-white/50 max-w-xl mx-auto mb-10 leading-relaxed">
            Teach your computer to recognize images, sounds, and body poses. Collect samples from your webcam or mic, train a model, and get live predictions — all in your browser.
          </motion.p>

          <motion.div variants={fadeUp} custom={3} className="flex flex-col sm:flex-row items-center justify-center gap-3">
            <button
              onClick={() => navigate("/dashboard")}
              className="group flex items-center gap-2 px-6 py-3 bg-violet-600 hover:bg-violet-500 text-white rounded-xl font-medium transition-all hover:scale-[1.02] active:scale-[0.98]"
            >
              Start Training
              <ArrowRight className="h-4 w-4 group-hover:translate-x-0.5 transition-transform" />
            </button>
            <a href="#how" className="flex items-center gap-2 px-6 py-3 border border-white/10 hover:border-white/20 text-white/70 hover:text-white rounded-xl font-medium transition-all">
              <Play className="h-4 w-4" />
              See how it works
            </a>
          </motion.div>
        </motion.div>

        {/* HERO VISUAL */}
        <motion.div
          initial={{ opacity: 0, y: 40 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5, duration: 0.8, ease: "easeOut" }}
          className="mt-20 grid grid-cols-3 gap-4 max-w-2xl mx-auto"
        >
          {[
            { icon: Camera, label: "Image", color: "from-violet-500/20 to-violet-600/5", border: "border-violet-500/20", iconColor: "text-violet-400", count: "124 samples" },
            { icon: Mic, label: "Sound", color: "from-indigo-500/20 to-indigo-600/5", border: "border-indigo-500/20", iconColor: "text-indigo-400", count: "88 samples" },
            { icon: PersonStanding, label: "Pose", color: "from-cyan-500/20 to-cyan-600/5", border: "border-cyan-500/20", iconColor: "text-cyan-400", count: "56 samples" },
          ].map((item) => (
            <div key={item.label} className={`rounded-2xl bg-gradient-to-br ${item.color} border ${item.border} p-5 flex flex-col items-center gap-3 text-center`}>
              <div className={`h-10 w-10 rounded-xl bg-white/5 flex items-center justify-center ${item.iconColor}`}>
                <item.icon className="h-5 w-5" />
              </div>
              <div>
                <p className="font-semibold text-white text-sm">{item.label}</p>
                <p className="text-xs text-white/40 mt-0.5">{item.count}</p>
              </div>
              <div className="w-full bg-white/5 rounded-full h-1.5">
                <div className={`h-1.5 rounded-full bg-gradient-to-r ${item.label === "Image" ? "from-violet-400 to-violet-600" : item.label === "Sound" ? "from-indigo-400 to-indigo-600" : "from-cyan-400 to-cyan-600"}`} style={{ width: item.label === "Image" ? "82%" : item.label === "Sound" ? "94%" : "100%" }} />
              </div>
            </div>
          ))}
        </motion.div>
      </section>

      {/* HOW IT WORKS */}
      <section id="how" className="py-24 px-6 border-t border-white/5">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <p className="text-xs uppercase tracking-widest text-violet-400 font-medium mb-3">Process</p>
            <h2 className="text-3xl md:text-4xl font-bold">Train a model in 4 steps</h2>
          </div>
          <div className="grid md:grid-cols-4 gap-6">
            {[
              { n: "01", title: "Create a project", desc: "Choose between Image, Sound, or Pose detection.", color: "bg-violet-500/10 text-violet-400" },
              { n: "02", title: "Add classes", desc: "Name what you want to recognize — 'Cat', 'Dog', 'Yes', 'No'.", color: "bg-indigo-500/10 text-indigo-400" },
              { n: "03", title: "Collect samples", desc: "Use your webcam or mic to gather examples for each class.", color: "bg-cyan-500/10 text-cyan-400" },
              { n: "04", title: "Train & predict", desc: "Hit train, then watch real-time predictions appear live.", color: "bg-emerald-500/10 text-emerald-400" },
            ].map((step) => (
              <div key={step.n} className="relative">
                <div className={`inline-flex items-center justify-center h-9 w-9 rounded-xl text-sm font-bold mb-4 ${step.color}`}>
                  {step.n}
                </div>
                <h3 className="font-semibold text-white mb-2">{step.title}</h3>
                <p className="text-sm text-white/45 leading-relaxed">{step.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* TRAINERS */}
      <section id="trainers" className="py-24 px-6 border-t border-white/5">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-16">
            <p className="text-xs uppercase tracking-widest text-violet-400 font-medium mb-3">Capabilities</p>
            <h2 className="text-3xl md:text-4xl font-bold">Three ways to teach</h2>
            <p className="text-white/45 mt-4 max-w-lg mx-auto">Pick the trainer that fits your use case. Each runs entirely in-browser using TensorFlow.js.</p>
          </div>
          <div className="grid md:grid-cols-3 gap-5">
            {[
              {
                icon: Camera,
                name: "Image Classification",
                path: "/trainer/image",
                accentClass: "from-violet-600 to-violet-800",
                borderClass: "border-violet-500/20",
                tagColor: "bg-violet-500/15 text-violet-300",
                tags: ["MobileNet", "Transfer learning", "Real-time webcam"],
                desc: "Train a model to distinguish objects, hand signs, facial expressions, or scenes using your camera.",
              },
              {
                icon: Mic,
                name: "Sound Recognition",
                path: "/trainer/sound",
                accentClass: "from-indigo-600 to-indigo-800",
                borderClass: "border-indigo-500/20",
                tagColor: "bg-indigo-500/15 text-indigo-300",
                tags: ["Audio features", "1-second clips", "Live mic detection"],
                desc: "Record short audio clips to recognize words, claps, whistles, or any repeatable sound.",
              },
              {
                icon: PersonStanding,
                name: "Pose Detection",
                path: "/trainer/pose",
                accentClass: "from-cyan-600 to-cyan-800",
                borderClass: "border-cyan-500/20",
                tagColor: "bg-cyan-500/15 text-cyan-300",
                tags: ["MoveNet", "17 keypoints", "Gesture training"],
                desc: "Capture body poses and gestures. Great for fitness tracking, sign language, and creative control.",
              },
            ].map((trainer) => (
              <div key={trainer.name} className={`group rounded-2xl border ${trainer.borderClass} bg-white/[0.03] hover:bg-white/[0.06] transition-all p-6 flex flex-col gap-4`}>
                <div className={`h-11 w-11 rounded-xl bg-gradient-to-br ${trainer.accentClass} flex items-center justify-center`}>
                  <trainer.icon className="h-5 w-5 text-white" />
                </div>
                <div>
                  <h3 className="font-semibold text-white mb-1.5">{trainer.name}</h3>
                  <p className="text-sm text-white/45 leading-relaxed">{trainer.desc}</p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {trainer.tags.map((tag) => (
                    <span key={tag} className={`text-xs px-2 py-0.5 rounded-full font-medium ${trainer.tagColor}`}>{tag}</span>
                  ))}
                </div>
                <button
                  onClick={() => navigate("/dashboard")}
                  className="mt-auto flex items-center gap-1.5 text-sm font-medium text-white/60 group-hover:text-white transition-colors"
                >
                  Try it <ArrowRight className="h-3.5 w-3.5 group-hover:translate-x-0.5 transition-transform" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* FEATURES ROW */}
      <section className="py-24 px-6 border-t border-white/5">
        <div className="max-w-6xl mx-auto grid md:grid-cols-3 gap-8 text-center">
          {[
            { icon: Brain, title: "Runs in-browser", desc: "TensorFlow.js handles all ML locally. Your data never leaves your device." },
            { icon: Zap, title: "Train in seconds", desc: "Transfer learning from MobileNet means you only need a few dozen samples." },
            { icon: Download, title: "Export your model", desc: "Download your trained model as JSON and use it anywhere TF.js runs." },
          ].map((f) => (
            <div key={f.title} className="flex flex-col items-center gap-3">
              <div className="h-10 w-10 rounded-xl bg-white/5 flex items-center justify-center text-violet-400 mb-1">
                <f.icon className="h-5 w-5" />
              </div>
              <h3 className="font-semibold text-white">{f.title}</h3>
              <p className="text-sm text-white/45 leading-relaxed max-w-xs">{f.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* CTA */}
      <section className="py-24 px-6 border-t border-white/5">
        <div className="max-w-2xl mx-auto text-center">
          <h2 className="text-3xl md:text-4xl font-bold mb-4">Ready to teach your machine?</h2>
          <p className="text-white/45 mb-8">Open the app, create a project, and you'll have a working model in under 5 minutes.</p>
          <button
            onClick={() => navigate("/dashboard")}
            className="group inline-flex items-center gap-2 px-8 py-3.5 bg-violet-600 hover:bg-violet-500 text-white rounded-xl font-medium transition-all hover:scale-[1.02] active:scale-[0.98]"
          >
            Start Training Now
            <ArrowRight className="h-4 w-4 group-hover:translate-x-0.5 transition-transform" />
          </button>
        </div>
      </section>

      <footer className="border-t border-white/5 py-8 px-6">
        <div className="max-w-6xl mx-auto flex items-center justify-between text-xs text-white/25">
          <span>Teachable Machine — powered by TensorFlow.js</span>
          <span>Built with React + Vite</span>
        </div>
      </footer>
    </div>
  );
}
