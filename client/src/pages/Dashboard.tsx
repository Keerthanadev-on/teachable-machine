import { useState } from "react";
import { useLocation } from "wouter";
import { Plus, Brain, Camera, Mic, PersonStanding, ArrowRight, Trash2, ChevronRight } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { toast } from "sonner";

type ProjectType = "image" | "sound" | "pose";

interface Project {
  id: string;
  name: string;
  type: ProjectType;
  createdAt: Date;
  sampleCount: number;
}

const TYPE_META = {
  image: { icon: Camera, label: "Image", color: "from-violet-600 to-violet-800", tag: "bg-violet-500/15 text-violet-300", border: "border-violet-500/20" },
  sound: { icon: Mic, label: "Sound", color: "from-indigo-600 to-indigo-800", tag: "bg-indigo-500/15 text-indigo-300", border: "border-indigo-500/20" },
  pose: { icon: PersonStanding, label: "Pose", color: "from-cyan-600 to-cyan-800", tag: "bg-cyan-500/15 text-cyan-300", border: "border-cyan-500/20" },
};

export default function Dashboard() {
  const [, navigate] = useLocation();
  const [projects, setProjects] = useState<Project[]>([]);
  const [showNew, setShowNew] = useState(false);
  const [newName, setNewName] = useState("");
  const [newType, setNewType] = useState<ProjectType>("image");

  const createProject = () => {
    if (!newName.trim()) { toast.error("Give your project a name"); return; }
    const p: Project = {
      id: Date.now().toString(),
      name: newName.trim(),
      type: newType,
      createdAt: new Date(),
      sampleCount: 0,
    };
    setProjects((prev) => [p, ...prev]);
    setNewName("");
    setShowNew(false);
    toast.success("Project created!");
  };

  const deleteProject = (id: string) => {
    setProjects((prev) => prev.filter((p) => p.id !== id));
    toast.success("Project deleted");
  };

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white">
      {/* NAV */}
      <nav className="fixed top-0 w-full z-50 border-b border-white/5 bg-[#0a0a0f]/80 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-6 flex items-center justify-between h-16">
          <button onClick={() => navigate("/")} className="flex items-center gap-2.5">
            <div className="h-7 w-7 rounded-lg bg-gradient-to-br from-violet-500 to-indigo-600 flex items-center justify-center">
              <Brain className="h-4 w-4 text-white" />
            </div>
            <span className="font-semibold text-white tracking-tight">Teachable Machine</span>
          </button>
          <button
            onClick={() => setShowNew(true)}
            className="flex items-center gap-2 px-4 py-1.5 text-sm bg-violet-600 hover:bg-violet-500 text-white rounded-full font-medium transition-colors"
          >
            <Plus className="h-3.5 w-3.5" /> New Project
          </button>
        </div>
      </nav>

      <main className="pt-24 pb-16 px-6 max-w-6xl mx-auto">
        <div className="mb-10">
          <h1 className="text-2xl font-bold text-white">Your Projects</h1>
          <p className="text-white/40 text-sm mt-1">Select a project to open its trainer.</p>
        </div>

        {/* NEW PROJECT MODAL */}
        <AnimatePresence>
          {showNew && (
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              className="mb-8 rounded-2xl border border-white/10 bg-white/[0.04] p-6"
            >
              <h2 className="font-semibold text-white mb-5">New Project</h2>
              <div className="space-y-5">
                <div>
                  <label className="text-xs text-white/50 uppercase tracking-wider font-medium mb-2 block">Project Name</label>
                  <input
                    autoFocus
                    type="text"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && createProject()}
                    placeholder="e.g. Hand Sign Detector"
                    className="w-full px-4 py-2.5 bg-white/5 border border-white/10 rounded-xl text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-violet-500/50 text-sm"
                  />
                </div>
                <div>
                  <label className="text-xs text-white/50 uppercase tracking-wider font-medium mb-2 block">Trainer Type</label>
                  <div className="grid grid-cols-3 gap-3">
                    {(["image", "sound", "pose"] as ProjectType[]).map((type) => {
                      const m = TYPE_META[type];
                      return (
                        <button
                          key={type}
                          onClick={() => setNewType(type)}
                          className={`flex flex-col items-center gap-2.5 p-4 rounded-xl border transition-all ${
                            newType === type
                              ? "border-violet-500/50 bg-violet-500/10"
                              : "border-white/5 bg-white/[0.02] hover:border-white/10"
                          }`}
                        >
                          <div className={`h-9 w-9 rounded-lg bg-gradient-to-br ${m.color} flex items-center justify-center`}>
                            <m.icon className="h-4.5 w-4.5 text-white" style={{ height: 18, width: 18 }} />
                          </div>
                          <span className="text-sm font-medium text-white">{m.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div className="flex gap-3 pt-1">
                  <button
                    onClick={createProject}
                    className="px-5 py-2 bg-violet-600 hover:bg-violet-500 text-white rounded-lg text-sm font-medium transition-colors"
                  >
                    Create
                  </button>
                  <button
                    onClick={() => { setShowNew(false); setNewName(""); }}
                    className="px-5 py-2 border border-white/10 hover:border-white/20 text-white/60 hover:text-white rounded-lg text-sm font-medium transition-all"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* PROJECTS GRID */}
        {projects.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-24 text-center">
            <div className="h-16 w-16 rounded-2xl bg-white/[0.04] border border-white/5 flex items-center justify-center mb-5">
              <Brain className="h-7 w-7 text-white/20" />
            </div>
            <p className="font-medium text-white/40 mb-1">No projects yet</p>
            <p className="text-sm text-white/25 mb-6">Create your first project to start training a model</p>
            <button
              onClick={() => setShowNew(true)}
              className="flex items-center gap-2 px-5 py-2.5 bg-violet-600 hover:bg-violet-500 text-white rounded-xl text-sm font-medium transition-colors"
            >
              <Plus className="h-4 w-4" /> Create Project
            </button>
          </div>
        ) : (
          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
            <AnimatePresence>
              {projects.map((p, i) => {
                const m = TYPE_META[p.type];
                return (
                  <motion.div
                    key={p.id}
                    initial={{ opacity: 0, y: 16 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ delay: i * 0.05 }}
                    className={`group relative rounded-2xl border ${m.border} bg-white/[0.03] hover:bg-white/[0.06] transition-all p-5 flex flex-col gap-4`}
                  >
                    <div className="flex items-start justify-between">
                      <div className={`h-10 w-10 rounded-xl bg-gradient-to-br ${m.color} flex items-center justify-center`}>
                        <m.icon className="h-5 w-5 text-white" />
                      </div>
                      <button
                        onClick={() => deleteProject(p.id)}
                        className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg hover:bg-red-500/10 text-white/30 hover:text-red-400 transition-all"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                    <div>
                      <h3 className="font-semibold text-white">{p.name}</h3>
                      <div className="flex items-center gap-2 mt-1.5">
                        <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${m.tag}`}>{m.label}</span>
                        <span className="text-xs text-white/25">{p.sampleCount} samples</span>
                      </div>
                    </div>
                    <button
                      onClick={() => navigate(`/trainer/${p.type}/${p.id}`)}
                      className="flex items-center justify-between w-full mt-auto pt-3 border-t border-white/5 text-sm text-white/50 hover:text-white transition-colors group/btn"
                    >
                      <span>Open Trainer</span>
                      <ChevronRight className="h-4 w-4 group-hover/btn:translate-x-0.5 transition-transform" />
                    </button>
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>
        )}

        {/* QUICK GUIDE */}
        {projects.length > 0 && (
          <div className="mt-16 rounded-2xl border border-white/5 bg-white/[0.02] p-8">
            <h2 className="font-semibold text-white mb-5">Quick Guide</h2>
            <div className="grid md:grid-cols-3 gap-6">
              {[
                { step: "1", title: "Add classes", desc: "Define what you want to recognize — give each category a name." },
                { step: "2", title: "Collect samples", desc: "Use your webcam or mic to capture training examples per class." },
                { step: "3", title: "Train & test", desc: "Click Train and watch the model learn. Then test live predictions." },
              ].map((g) => (
                <div key={g.step} className="flex gap-3">
                  <div className="flex-shrink-0 h-6 w-6 rounded-full bg-violet-500/15 text-violet-400 text-xs font-bold flex items-center justify-center mt-0.5">
                    {g.step}
                  </div>
                  <div>
                    <p className="font-medium text-white text-sm">{g.title}</p>
                    <p className="text-xs text-white/40 mt-0.5 leading-relaxed">{g.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
