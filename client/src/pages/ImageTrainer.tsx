import { useState, useRef, useEffect, useCallback } from "react";
import { useLocation } from "wouter";
import { ArrowLeft, Plus, Trash2, Play, Pause, Download, Camera, Loader2, Brain, CheckCircle } from "lucide-react";
import { toast } from "sonner";
import { motion, AnimatePresence } from "framer-motion";
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgl";
import {
  loadMobileNetModel, createClassificationModel, trainClassificationModel,
  predictImage, extractFeaturesFromImage, canvasToBlob,
  createOneHotLabels, saveModelToJSON, type TrainingData,
} from "@/lib/mlUtils";

interface TrainingClass {
  id: number;
  name: string;
  samples: Array<{ id: number; url: string }>;
}

export default function ImageTrainer({ projectId }: { projectId: number }) {
  const [, navigate] = useLocation();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [classes, setClasses] = useState<TrainingClass[]>([]);
  const [newClassName, setNewClassName] = useState("");
  const [isTraining, setIsTraining] = useState(false);
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [mobilenetModel, setMobilenetModel] = useState<any>(null);
  const [mobilenetLoading, setMobilenetLoading] = useState(true);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictions, setPredictions] = useState<Array<{ className: string; confidence: number }>>([]);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [capturingClass, setCapturingClass] = useState<number | null>(null);
  const predictionIntervalRef = useRef<NodeJS.Timeout | null>(null);
  const classIdRef = useRef(0);

  useEffect(() => {
    const init = async () => {
      try {
        setMobilenetLoading(true);
        const m = await loadMobileNetModel();
        setMobilenetModel(m);
        toast.success("ML model ready");
      } catch {
        toast.error("Failed to load ML model");
      } finally {
        setMobilenetLoading(false);
      }
    };
    init();
  }, []);

  useEffect(() => {
    let stream: MediaStream | null = null;
    const initWebcam = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        if (videoRef.current) videoRef.current.srcObject = stream;
      } catch { toast.error("Webcam access denied"); }
    };
    initWebcam();
    return () => { stream?.getTracks().forEach((t) => t.stop()); };
  }, []);

  useEffect(() => () => {
    if (predictionIntervalRef.current) clearInterval(predictionIntervalRef.current);
  }, []);

  const addclass = () => {
    if (!newClassName.trim()) { toast.error("Enter a class name"); return; }
    classIdRef.current += 1;
    setClasses((prev) => [...prev, { id: classIdRef.current, name: newClassName.trim(), samples: [] }]);
    setNewClassName("");
  };

  const captureImage = async (classId: number) => {
    if (!videoRef.current || !canvasRef.current) return;
    setCapturingClass(classId);
    try {
      const ctx = canvasRef.current.getContext("2d")!;
      ctx.drawImage(videoRef.current, 0, 0, 224, 224);
      const blob = await canvasToBlob(canvasRef.current);
      const url = URL.createObjectURL(blob);
      setClasses((prev) => prev.map((c) => c.id === classId ? { ...c, samples: [...c.samples, { id: Date.now(), url }] } : c));
    } catch { toast.error("Capture failed"); }
    finally { setCapturingClass(null); }
  };

  const trainModel = async () => {
    if (classes.length < 2) { toast.error("Need at least 2 classes"); return; }
    if (classes.some((c) => c.samples.length === 0)) { toast.error("Each class needs samples"); return; }
    if (!mobilenetModel) { toast.error("ML model not ready"); return; }

    setIsTraining(true);
    setTrainingProgress(0);
    try {
      const trainingData: TrainingData[] = [];
      for (let i = 0; i < classes.length; i++) {
        for (const sample of classes[i].samples) {
          const img = new Image();
          img.crossOrigin = "anonymous";
          await new Promise<void>((res, rej) => { img.onload = () => res(); img.onerror = rej; img.src = sample.url; });
          const features = await extractFeaturesFromImage(img, mobilenetModel);
          const labels = tf.tensor2d([createOneHotLabels(i, classes.length)]);
          trainingData.push({ xs: features, ys: labels });
        }
      }
      const cls = createClassificationModel(classes.length);
      await trainClassificationModel(cls, trainingData, 50, (epoch) => {
        setTrainingProgress(((epoch + 1) / 50) * 100);
      });
      setModel(cls);
      toast.success("Model trained!");
    } catch { toast.error("Training failed"); }
    finally { setIsTraining(false); }
  };

  const startPrediction = () => {
    if (!model || !mobilenetModel) { toast.error("Train a model first"); return; }
    setIsPredicting(true);
    predictionIntervalRef.current = setInterval(async () => {
      if (videoRef.current && model && mobilenetModel) {
        try {
          const results = await predictImage(videoRef.current, mobilenetModel, model, classes.map((c) => c.name));
          setPredictions(results);
        } catch {}
      }
    }, 500);
  };

  const stopPrediction = () => {
    if (predictionIntervalRef.current) { clearInterval(predictionIntervalRef.current); predictionIntervalRef.current = null; }
    setIsPredicting(false);
    setPredictions([]);
  };

  const exportModel = async () => {
    if (!model) { toast.error("Train first"); return; }
    const data = await saveModelToJSON(model, { classNames: classes.map((c) => c.name), imageSize: 224, timestamp: Date.now() });
    const blob = new Blob([JSON.stringify(data)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `model-image-${Date.now()}.json`;
    a.click();
    toast.success("Model exported!");
  };

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white">
      {/* NAV */}
      <nav className="fixed top-0 w-full z-50 border-b border-white/5 bg-[#0a0a0f]/80 backdrop-blur-xl">
        <div className="max-w-6xl mx-auto px-6 flex items-center gap-4 h-16">
          <button onClick={() => navigate("/dashboard")} className="flex items-center gap-1.5 text-white/50 hover:text-white transition-colors text-sm">
            <ArrowLeft className="h-4 w-4" /> Dashboard
          </button>
          <span className="text-white/20">/</span>
          <span className="font-medium text-white text-sm">Image Classifier</span>
          <div className="ml-auto flex items-center gap-2">
            {mobilenetLoading && <span className="text-xs text-white/30 flex items-center gap-1.5"><Loader2 className="h-3 w-3 animate-spin" /> Loading model...</span>}
            {!mobilenetLoading && <span className="text-xs text-emerald-400 flex items-center gap-1.5"><CheckCircle className="h-3 w-3" /> Model ready</span>}
          </div>
        </div>
      </nav>

      <main className="pt-20 max-w-6xl mx-auto px-6 py-8">
        <div className="grid lg:grid-cols-[1fr_320px] gap-6">

          {/* LEFT */}
          <div className="space-y-5">
            {/* WEBCAM */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] overflow-hidden">
              <div className="px-5 py-3.5 border-b border-white/5 flex items-center justify-between">
                <span className="font-medium text-sm text-white flex items-center gap-2"><Camera className="h-4 w-4 text-violet-400" /> Webcam</span>
                {isPredicting && (
                  <span className="flex items-center gap-1.5 text-xs text-emerald-400 font-medium">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" /> Live
                  </span>
                )}
              </div>
              <div className="aspect-video bg-black relative">
                <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover" />
                <canvas ref={canvasRef} className="hidden" width={224} height={224} />
              </div>
            </div>

            {/* CLASSES */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4">Classes</h2>
              <div className="flex gap-2 mb-5">
                <input
                  type="text"
                  value={newClassName}
                  onChange={(e) => setNewClassName(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addclass()}
                  placeholder="Class name (e.g. Cat, Dog)"
                  className="flex-1 px-3.5 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-violet-500/40"
                />
                <button onClick={addclass} className="px-4 py-2 bg-violet-600 hover:bg-violet-500 text-white rounded-lg text-sm font-medium transition-colors flex items-center gap-1.5">
                  <Plus className="h-4 w-4" /> Add
                </button>
              </div>

              {classes.length === 0 && (
                <p className="text-sm text-white/30 text-center py-6">Add at least 2 classes to get started</p>
              )}

              <div className="space-y-3">
                <AnimatePresence>
                  {classes.map((cls) => (
                    <motion.div
                      key={cls.id}
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, x: -16 }}
                      className="rounded-xl border border-white/5 bg-white/[0.03] p-4"
                    >
                      <div className="flex items-center justify-between mb-3">
                        <div>
                          <p className="font-medium text-white text-sm">{cls.name}</p>
                          <p className="text-xs text-white/35 mt-0.5">{cls.samples.length} sample{cls.samples.length !== 1 ? "s" : ""}</p>
                        </div>
                        <button
                          onClick={() => setClasses((prev) => prev.filter((c) => c.id !== cls.id))}
                          className="p-1.5 rounded-lg hover:bg-red-500/10 text-white/25 hover:text-red-400 transition-all"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      {cls.samples.length > 0 && (
                        <div className="flex gap-1.5 flex-wrap mb-3">
                          {cls.samples.slice(-8).map((s) => (
                            <img key={s.id} src={s.url} alt="" className="h-10 w-10 rounded-lg object-cover border border-white/5" />
                          ))}
                          {cls.samples.length > 8 && <div className="h-10 w-10 rounded-lg bg-white/5 border border-white/5 flex items-center justify-center text-xs text-white/40">+{cls.samples.length - 8}</div>}
                        </div>
                      )}
                      <button
                        onClick={() => captureImage(cls.id)}
                        disabled={capturingClass !== null}
                        className="w-full py-2 bg-violet-600/20 hover:bg-violet-600/30 border border-violet-500/20 text-violet-300 rounded-lg text-sm font-medium transition-all flex items-center justify-center gap-2 disabled:opacity-50"
                      >
                        {capturingClass === cls.id ? <Loader2 className="h-4 w-4 animate-spin" /> : <Camera className="h-4 w-4" />}
                        {capturingClass === cls.id ? "Capturing..." : "Capture Sample"}
                      </button>
                    </motion.div>
                  ))}
                </AnimatePresence>
              </div>
            </div>
          </div>

          {/* RIGHT SIDEBAR */}
          <div className="space-y-4">
            {/* TRAIN */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4 flex items-center gap-2"><Brain className="h-4 w-4 text-violet-400" /> Training</h2>
              {isTraining && (
                <div className="mb-4">
                  <div className="flex justify-between text-xs text-white/40 mb-1.5">
                    <span>Epoch progress</span>
                    <span>{Math.round(trainingProgress)}%</span>
                  </div>
                  <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                    <motion.div
                      className="h-full bg-violet-500 rounded-full"
                      animate={{ width: `${trainingProgress}%` }}
                      transition={{ duration: 0.3 }}
                    />
                  </div>
                </div>
              )}
              <button
                onClick={trainModel}
                disabled={isTraining || classes.length < 2 || mobilenetLoading}
                className="w-full py-2.5 bg-violet-600 hover:bg-violet-500 disabled:opacity-40 text-white rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2"
              >
                {isTraining ? <><Loader2 className="h-4 w-4 animate-spin" /> Training...</> : "Train Model"}
              </button>
              {model && (
                <button
                  onClick={exportModel}
                  className="w-full mt-2 py-2.5 border border-white/10 hover:border-white/20 text-white/60 hover:text-white rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2"
                >
                  <Download className="h-4 w-4" /> Export Model
                </button>
              )}
            </div>

            {/* PREDICT */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4">Predictions</h2>
              <button
                onClick={isPredicting ? stopPrediction : startPrediction}
                disabled={!model}
                className={`w-full py-2.5 rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2 disabled:opacity-40 ${
                  isPredicting
                    ? "bg-red-500/15 border border-red-500/20 text-red-400 hover:bg-red-500/25"
                    : "bg-emerald-600/20 border border-emerald-500/20 text-emerald-400 hover:bg-emerald-600/30"
                }`}
              >
                {isPredicting ? <><Pause className="h-4 w-4" /> Stop</> : <><Play className="h-4 w-4" /> Start Prediction</>}
              </button>

              <AnimatePresence>
                {predictions.length > 0 && (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4 space-y-2.5">
                    {predictions.map((pred, i) => (
                      <div key={i}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-white/70 font-medium">{pred.className}</span>
                          <span className={`font-semibold ${i === 0 ? "text-violet-400" : "text-white/35"}`}>{pred.confidence.toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                          <motion.div
                            className={`h-full rounded-full ${i === 0 ? "bg-violet-500" : "bg-white/15"}`}
                            animate={{ width: `${pred.confidence}%` }}
                            transition={{ duration: 0.2 }}
                          />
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
