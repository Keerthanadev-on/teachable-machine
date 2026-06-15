import { useState, useRef, useEffect } from "react";
import { useLocation } from "wouter";
import { ArrowLeft, Plus, Trash2, Play, Pause, Download, Camera, Loader2, Brain, PersonStanding } from "lucide-react";
import { toast } from "sonner";
import { motion, AnimatePresence } from "framer-motion";
import * as tf from "@tensorflow/tfjs";
import * as poseDetection from "@tensorflow-models/pose-detection";
import { createOneHotLabels } from "@/lib/mlUtils";

interface TrainingClass {
  id: number;
  name: string;
  samples: number;
}

function createPoseModel(numClasses: number): tf.Sequential {
  return tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [51], units: 128, activation: "relu" }),
      tf.layers.dropout({ rate: 0.3 }),
      tf.layers.dense({ units: 64, activation: "relu" }),
      tf.layers.dense({ units: numClasses, activation: "softmax" }),
    ],
  });
}

export default function PoseTrainer({ projectId }: { projectId: number }) {
  const [, navigate] = useLocation();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const detectorRef = useRef<any>(null);
  const [classes, setClasses] = useState<TrainingClass[]>([]);
  const [newClassName, setNewClassName] = useState("");
  const [capturingClass, setCapturingClass] = useState<number | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictions, setPredictions] = useState<Array<{ className: string; confidence: number }>>([]);
  const [detectorReady, setDetectorReady] = useState(false);
  const [poseVisible, setPoseVisible] = useState(false);
  const trainingDataRef = useRef<Array<{ xs: tf.Tensor; ys: tf.Tensor }>>([]);
  const classIdRef = useRef(0);
  const predIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const drawIntervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    const init = async () => {
      try {
        await tf.setBackend("webgl");
        const detector = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet,
          { modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
        );
        detectorRef.current = detector;
        setDetectorReady(true);
        toast.success("Pose detector ready");
      } catch { toast.error("Failed to load pose detector"); }
    };
    init();
  }, []);

  useEffect(() => {
    let stream: MediaStream | null = null;
    const initWebcam = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 640, height: 480 } });
        if (videoRef.current) videoRef.current.srcObject = stream;
      } catch { toast.error("Webcam access denied"); }
    };
    initWebcam();
    return () => { stream?.getTracks().forEach((t) => t.stop()); };
  }, []);

  // Draw pose skeleton
  useEffect(() => {
    if (!detectorReady) return;
    drawIntervalRef.current = setInterval(async () => {
      if (!videoRef.current || !canvasRef.current || !detectorRef.current) return;
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d")!;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      try {
        const poses = await detectorRef.current.estimatePoses(videoRef.current);
        if (poses?.[0]) {
          setPoseVisible(true);
          const kp = poses[0].keypoints;
          const pairs = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
          ctx.strokeStyle = "rgba(139, 92, 246, 0.8)";
          ctx.lineWidth = 2;
          for (const [a, b] of pairs) {
            if (kp[a]?.score > 0.3 && kp[b]?.score > 0.3) {
              ctx.beginPath();
              ctx.moveTo(kp[a].x * canvas.width / 640, kp[a].y * canvas.height / 480);
              ctx.lineTo(kp[b].x * canvas.width / 640, kp[b].y * canvas.height / 480);
              ctx.stroke();
            }
          }
          for (const k of kp) {
            if (k.score > 0.3) {
              ctx.fillStyle = "rgba(167, 139, 250, 0.9)";
              ctx.beginPath();
              ctx.arc(k.x * canvas.width / 640, k.y * canvas.height / 480, 4, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        } else {
          setPoseVisible(false);
        }
      } catch {}
    }, 100);
    return () => { if (drawIntervalRef.current) clearInterval(drawIntervalRef.current); };
  }, [detectorReady]);

  const addClass = () => {
    if (!newClassName.trim()) { toast.error("Enter a class name"); return; }
    classIdRef.current += 1;
    setClasses((prev) => [...prev, { id: classIdRef.current, name: newClassName.trim(), samples: 0 }]);
    setNewClassName("");
  };

  const capturePose = async (classId: number) => {
    if (!detectorRef.current || !videoRef.current) return;
    setCapturingClass(classId);
    let count = 0;

    const capture = async () => {
      try {
        const poses = await detectorRef.current.estimatePoses(videoRef.current);
        if (poses?.[0]) {
          const kp = poses[0].keypoints;
          const features: number[] = [];
          for (const k of kp) { features.push(k.x / 640, k.y / 480, k.score ?? 0); }
          const classIdx = classes.findIndex((c) => c.id === classId);
          const xs = tf.tensor2d([features]);
          const ys = tf.tensor2d([createOneHotLabels(classIdx, classes.length)]);
          trainingDataRef.current.push({ xs, ys });
          count++;
          setClasses((prev) => prev.map((c) => c.id === classId ? { ...c, samples: c.samples + 1 } : c));
        }
      } catch {}
    };

    const interval = setInterval(capture, 200);
    setTimeout(() => {
      clearInterval(interval);
      setCapturingClass(null);
      if (count > 0) toast.success(`Captured ${count} frames`);
      else toast.error("No pose detected");
    }, 2000);
  };

  const trainModel = async () => {
    if (classes.length < 2) { toast.error("Need at least 2 classes"); return; }
    if (classes.some((c) => c.samples === 0)) { toast.error("Each class needs samples"); return; }

    setIsTraining(true);
    try {
      const xs = tf.concat(trainingDataRef.current.map((d) => d.xs), 0);
      const ys = tf.concat(trainingDataRef.current.map((d) => d.ys), 0);
      const m = createPoseModel(classes.length);
      m.compile({ optimizer: tf.train.adam(0.001), loss: "categoricalCrossentropy", metrics: ["accuracy"] });
      await m.fit(xs, ys, {
        epochs: 50, batchSize: 16, shuffle: true,
        callbacks: { onEpochEnd: (epoch) => setTrainingProgress(((epoch + 1) / 50) * 100) },
      });
      xs.dispose(); ys.dispose();
      setModel(m);
      toast.success("Model trained!");
    } catch { toast.error("Training failed"); }
    finally { setIsTraining(false); }
  };

  const startPrediction = () => {
    if (!model || !detectorRef.current) { toast.error("Train first"); return; }
    setIsPredicting(true);
    predIntervalRef.current = setInterval(async () => {
      if (!videoRef.current || !model || !detectorRef.current) return;
      try {
        const poses = await detectorRef.current.estimatePoses(videoRef.current);
        if (poses?.[0]) {
          const kp = poses[0].keypoints;
          const features: number[] = [];
          for (const k of kp) { features.push(k.x / 640, k.y / 480, k.score ?? 0); }
          const pred = tf.tidy(() => model!.predict(tf.tensor2d([features])) as tf.Tensor);
          const probs = await pred.data();
          pred.dispose();
          const results = Array.from(probs).map((p, i) => ({ className: classes[i]?.name || `Class ${i}`, confidence: Number((p * 100).toFixed(1)) })).sort((a, b) => b.confidence - a.confidence);
          setPredictions(results);
        }
      } catch {}
    }, 300);
  };

  const stopPrediction = () => {
    if (predIntervalRef.current) { clearInterval(predIntervalRef.current); predIntervalRef.current = null; }
    setIsPredicting(false);
    setPredictions([]);
  };

  useEffect(() => () => {
    if (predIntervalRef.current) clearInterval(predIntervalRef.current);
    if (drawIntervalRef.current) clearInterval(drawIntervalRef.current);
  }, []);

  const exportModel = async () => {
    if (!model) return;
    const data = JSON.stringify({ modelJSON: model.toJSON(), metadata: { classNames: classes.map((c) => c.name), type: "pose" } });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
    a.download = `model-pose-${Date.now()}.json`;
    a.click();
    toast.success("Exported!");
  };

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white">
      <nav className="fixed top-0 w-full z-50 border-b border-white/5 bg-[#0a0a0f]/80 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-6 flex items-center gap-4 h-16">
          <button onClick={() => navigate("/dashboard")} className="flex items-center gap-1.5 text-white/50 hover:text-white transition-colors text-sm">
            <ArrowLeft className="h-4 w-4" /> Dashboard
          </button>
          <span className="text-white/20">/</span>
          <span className="font-medium text-white text-sm">Pose Trainer</span>
          <div className="ml-auto flex items-center gap-2">
            {detectorReady && <span className={`text-xs flex items-center gap-1.5 ${poseVisible ? "text-emerald-400" : "text-white/30"}`}>
              <span className={`h-1.5 w-1.5 rounded-full ${poseVisible ? "bg-emerald-400" : "bg-white/20"}`} />
              {poseVisible ? "Pose detected" : "No pose"}
            </span>}
          </div>
        </div>
      </nav>

      <main className="pt-20 max-w-6xl mx-auto px-6 py-8">
        <div className="grid lg:grid-cols-[1fr_320px] gap-6">
          <div className="space-y-5">
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] overflow-hidden">
              <div className="px-5 py-3.5 border-b border-white/5 flex items-center justify-between">
                <span className="font-medium text-sm text-white flex items-center gap-2"><PersonStanding className="h-4 w-4 text-cyan-400" /> Pose Preview</span>
                {!detectorReady && <span className="text-xs text-white/30 flex items-center gap-1.5"><Loader2 className="h-3 w-3 animate-spin" /> Loading detector...</span>}
              </div>
              <div className="aspect-video bg-black relative">
                <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover" />
                <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" width={640} height={480} />
                {capturingClass !== null && (
                  <div className="absolute bottom-4 left-1/2 -translate-x-1/2 px-4 py-2 bg-red-500/90 rounded-full text-white text-sm font-medium animate-pulse">
                    Capturing poses...
                  </div>
                )}
              </div>
            </div>

            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4">Classes</h2>
              <div className="flex gap-2 mb-5">
                <input type="text" value={newClassName} onChange={(e) => setNewClassName(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addClass()}
                  placeholder="Class name (e.g. Hands Up, T-Pose)"
                  className="flex-1 px-3.5 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-cyan-500/40" />
                <button onClick={addClass} className="px-4 py-2 bg-cyan-600 hover:bg-cyan-500 text-white rounded-lg text-sm font-medium transition-colors flex items-center gap-1.5">
                  <Plus className="h-4 w-4" /> Add
                </button>
              </div>
              {classes.length === 0 && <p className="text-sm text-white/30 text-center py-6">Add at least 2 classes</p>}
              <div className="space-y-3">
                <AnimatePresence>
                  {classes.map((cls) => (
                    <motion.div key={cls.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                      className="rounded-xl border border-white/5 bg-white/[0.03] p-4">
                      <div className="flex items-center justify-between mb-3">
                        <div>
                          <p className="font-medium text-white text-sm">{cls.name}</p>
                          <p className="text-xs text-white/35 mt-0.5">{cls.samples} frame{cls.samples !== 1 ? "s" : ""} captured</p>
                        </div>
                        <button onClick={() => setClasses((prev) => prev.filter((c) => c.id !== cls.id))} className="p-1.5 rounded-lg hover:bg-red-500/10 text-white/25 hover:text-red-400 transition-all">
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <button onClick={() => capturePose(cls.id)} disabled={capturingClass !== null || !detectorReady}
                        className="w-full py-2 bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-500/20 text-cyan-300 rounded-lg text-sm font-medium transition-all flex items-center justify-center gap-2 disabled:opacity-50">
                        {capturingClass === cls.id ? <><Loader2 className="h-4 w-4 animate-spin" /> Capturing 2s...</> : <><Camera className="h-4 w-4" /> Hold Pose & Capture</>}
                      </button>
                    </motion.div>
                  ))}
                </AnimatePresence>
              </div>
            </div>
          </div>

          <div className="space-y-4">
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4 flex items-center gap-2"><Brain className="h-4 w-4 text-cyan-400" /> Training</h2>
              {isTraining && (
                <div className="mb-4">
                  <div className="flex justify-between text-xs text-white/40 mb-1.5"><span>Progress</span><span>{Math.round(trainingProgress)}%</span></div>
                  <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                    <motion.div className="h-full bg-cyan-500 rounded-full" animate={{ width: `${trainingProgress}%` }} transition={{ duration: 0.3 }} />
                  </div>
                </div>
              )}
              <button onClick={trainModel} disabled={isTraining || classes.length < 2}
                className="w-full py-2.5 bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2">
                {isTraining ? <><Loader2 className="h-4 w-4 animate-spin" /> Training...</> : "Train Model"}
              </button>
              {model && (
                <button onClick={exportModel} className="w-full mt-2 py-2.5 border border-white/10 hover:border-white/20 text-white/60 hover:text-white rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2">
                  <Download className="h-4 w-4" /> Export Model
                </button>
              )}
            </div>

            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4">Predictions</h2>
              <button onClick={isPredicting ? stopPrediction : startPrediction} disabled={!model}
                className={`w-full py-2.5 rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2 disabled:opacity-40 ${isPredicting ? "bg-red-500/15 border border-red-500/20 text-red-400" : "bg-emerald-600/20 border border-emerald-500/20 text-emerald-400"}`}>
                {isPredicting ? <><Pause className="h-4 w-4" /> Stop</> : <><Play className="h-4 w-4" /> Start Prediction</>}
              </button>
              <AnimatePresence>
                {predictions.length > 0 && (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4 space-y-2.5">
                    {predictions.map((pred, i) => (
                      <div key={i}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-white/70 font-medium">{pred.className}</span>
                          <span className={`font-semibold ${i === 0 ? "text-cyan-400" : "text-white/35"}`}>{pred.confidence.toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                          <motion.div className={`h-full rounded-full ${i === 0 ? "bg-cyan-500" : "bg-white/15"}`} animate={{ width: `${pred.confidence}%` }} transition={{ duration: 0.2 }} />
                        </div>
                      </div>
                    ))}
                  </motion.div>
                )}
              </AnimatePresence>
              {!model && <p className="text-xs text-white/25 text-center mt-4">Train a model to start predicting</p>}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
