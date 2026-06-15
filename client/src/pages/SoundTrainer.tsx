import { useState, useRef, useEffect } from "react";
import { useLocation } from "wouter";
import { ArrowLeft, Plus, Trash2, Play, Pause, Download, Mic, Square, Loader2, Brain, CheckCircle } from "lucide-react";
import { toast } from "sonner";
import { motion, AnimatePresence } from "framer-motion";
import * as tf from "@tensorflow/tfjs";
import { createOneHotLabels } from "@/lib/mlUtils";

interface TrainingClass {
  id: number;
  name: string;
  samples: number;
}

function createAudioModel(numClasses: number): tf.Sequential {
  return tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [4096], units: 256, activation: "relu" }),
      tf.layers.dropout({ rate: 0.4 }),
      tf.layers.dense({ units: 128, activation: "relu" }),
      tf.layers.dense({ units: numClasses, activation: "softmax" }),
    ],
  });
}

export default function SoundTrainer({ projectId }: { projectId: number }) {
  const [, navigate] = useLocation();
  const [classes, setClasses] = useState<TrainingClass[]>([]);
  const [newClassName, setNewClassName] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [recordingClass, setRecordingClass] = useState<number | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictions, setPredictions] = useState<Array<{ className: string; confidence: number }>>([]);
  const [countdown, setCountdown] = useState<number | null>(null);
  const trainingDataRef = useRef<Array<{ xs: tf.Tensor; ys: tf.Tensor; classId: number }>>([]);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const classIdRef = useRef(0);
  const predIntervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => () => { if (predIntervalRef.current) clearInterval(predIntervalRef.current); }, []);

  const addClass = () => {
    if (!newClassName.trim()) { toast.error("Enter a class name"); return; }
    classIdRef.current += 1;
    setClasses((prev) => [...prev, { id: classIdRef.current, name: newClassName.trim(), samples: 0 }]);
    setNewClassName("");
  };

  const recordForClass = async (classId: number) => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      setRecordingClass(classId);
      setCountdown(3);

      await new Promise<void>((res) => {
        let c = 3;
        const timer = setInterval(() => {
          c--;
          setCountdown(c > 0 ? c : null);
          if (c <= 0) { clearInterval(timer); res(); }
        }, 1000);
      });

      setIsRecording(true);
      const audioCtx = new AudioContext();
      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];

      processor.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      source.connect(processor);
      processor.connect(audioCtx.destination);

      await new Promise<void>((res) => setTimeout(() => {
        processor.disconnect();
        source.disconnect();
        audioCtx.close();
        stream.getTracks().forEach((t) => t.stop());
        res();
      }, 1500));

      setIsRecording(false);

      // Flatten and normalize
      const flat = new Float32Array(chunks.reduce((acc, c) => acc + c.length, 0));
      let offset = 0;
      for (const c of chunks) { flat.set(c, offset); offset += c.length; }

      const audioTensor = tf.tidy(() => {
        const t = tf.tensor1d(flat);
        const mean = t.mean();
        const std = tf.sqrt(t.sub(mean).square().mean());
        const norm = t.sub(mean).div(std.add(1e-7));
        const size = 4096;
        return norm.shape[0] < size
          ? tf.concat1d([norm as tf.Tensor1D, tf.zeros([size - norm.shape[0]]) as tf.Tensor1D])
          : tf.slice(norm as tf.Tensor1D, [0], [size]);
      });

      const classIdx = classes.findIndex((c) => c.id === classId);
      const labels = tf.tensor2d([createOneHotLabels(classIdx, classes.length)]);
      trainingDataRef.current.push({ xs: audioTensor.expandDims(0), ys: labels, classId });

      setClasses((prev) => prev.map((c) => c.id === classId ? { ...c, samples: c.samples + 1 } : c));
      toast.success("Sample recorded!");
    } catch {
      toast.error("Recording failed — check mic permissions");
    } finally {
      setRecordingClass(null);
      setIsRecording(false);
      setCountdown(null);
    }
  };

  const trainModel = async () => {
    if (classes.length < 2) { toast.error("Need at least 2 classes"); return; }
    if (classes.some((c) => c.samples === 0)) { toast.error("Each class needs samples"); return; }

    setIsTraining(true);
    setTrainingProgress(0);
    try {
      const validData = trainingDataRef.current.filter((d) => classes.some((c, i) => c.id === d.classId || i >= 0));
      const xs = tf.concat(validData.map((d) => d.xs), 0);
      const ys = tf.concat(validData.map((d) => d.ys), 0);

      const m = createAudioModel(classes.length);
      m.compile({ optimizer: tf.train.adam(0.001), loss: "categoricalCrossentropy", metrics: ["accuracy"] });
      await m.fit(xs, ys, {
        epochs: 40,
        batchSize: 8,
        shuffle: true,
        callbacks: { onEpochEnd: (epoch) => setTrainingProgress(((epoch + 1) / 40) * 100) },
      });
      xs.dispose(); ys.dispose();
      setModel(m);
      toast.success("Model trained!");
    } catch { toast.error("Training failed"); }
    finally { setIsTraining(false); }
  };

  const startPrediction = async () => {
    if (!model) { toast.error("Train first"); return; }
    setIsPredicting(true);

    const predict = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const audioCtx = new AudioContext();
        const source = audioCtx.createMediaStreamSource(stream);
        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        const chunks: Float32Array[] = [];
        processor.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        source.connect(processor);
        processor.connect(audioCtx.destination);
        await new Promise<void>((res) => setTimeout(res, 1000));
        processor.disconnect(); source.disconnect(); audioCtx.close();
        stream.getTracks().forEach((t) => t.stop());

        const flat = new Float32Array(chunks.reduce((a, c) => a + c.length, 0));
        let off = 0; for (const c of chunks) { flat.set(c, off); off += c.length; }

        const pred = tf.tidy(() => {
          const t = tf.tensor1d(flat);
          const mean = t.mean();
          const std = tf.sqrt(t.sub(mean).square().mean());
          const norm = t.sub(mean).div(std.add(1e-7));
          const size = 4096;
          const sized = norm.shape[0] < size ? tf.concat1d([norm as tf.Tensor1D, tf.zeros([size - norm.shape[0]]) as tf.Tensor1D]) : tf.slice(norm as tf.Tensor1D, [0], [size]);
          return model!.predict(sized.expandDims(0)) as tf.Tensor;
        });
        const probs = await pred.data();
        pred.dispose();
        const results = Array.from(probs).map((p, i) => ({ className: classes[i]?.name || `Class ${i}`, confidence: Number((p * 100).toFixed(1)) })).sort((a, b) => b.confidence - a.confidence);
        setPredictions(results);
      } catch {}
    };

    predIntervalRef.current = setInterval(predict, 1500);
  };

  const stopPrediction = () => {
    if (predIntervalRef.current) { clearInterval(predIntervalRef.current); predIntervalRef.current = null; }
    setIsPredicting(false);
    setPredictions([]);
  };

  const exportModel = async () => {
    if (!model) { toast.error("Train first"); return; }
    const modelJSON = model.toJSON();
    const data = JSON.stringify({ modelJSON, metadata: { classNames: classes.map((c) => c.name), type: "sound" } });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
    a.download = `model-sound-${Date.now()}.json`;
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
          <span className="font-medium text-white text-sm">Sound Trainer</span>
        </div>
      </nav>

      <main className="pt-20 max-w-6xl mx-auto px-6 py-8">
        <div className="grid lg:grid-cols-[1fr_320px] gap-6">
          {/* LEFT */}
          <div className="space-y-5">
            {/* MIC VIZ */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-6 flex flex-col items-center gap-4">
              <div className={`h-20 w-20 rounded-full flex items-center justify-center transition-all ${isRecording ? "bg-red-500/20 border-2 border-red-500/40 animate-pulse" : "bg-indigo-500/10 border border-indigo-500/20"}`}>
                {countdown !== null ? (
                  <span className="text-3xl font-bold text-white">{countdown}</span>
                ) : (
                  <Mic className={`h-8 w-8 ${isRecording ? "text-red-400" : "text-indigo-400"}`} />
                )}
              </div>
              <p className="text-sm text-white/40">
                {isRecording ? "Recording 1.5s clip..." : countdown !== null ? "Get ready..." : "Click 'Record Sample' on a class below"}
              </p>
            </div>

            {/* CLASSES */}
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4">Classes</h2>
              <div className="flex gap-2 mb-5">
                <input
                  type="text"
                  value={newClassName}
                  onChange={(e) => setNewClassName(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addClass()}
                  placeholder="Class name (e.g. Clap, Silence)"
                  className="flex-1 px-3.5 py-2 bg-white/5 border border-white/10 rounded-lg text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
                />
                <button onClick={addClass} className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-medium transition-colors flex items-center gap-1.5">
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
                          <p className="text-xs text-white/35 mt-0.5">{cls.samples} sample{cls.samples !== 1 ? "s" : ""}</p>
                        </div>
                        <button onClick={() => setClasses((prev) => prev.filter((c) => c.id !== cls.id))} className="p-1.5 rounded-lg hover:bg-red-500/10 text-white/25 hover:text-red-400 transition-all">
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <button
                        onClick={() => recordForClass(cls.id)}
                        disabled={recordingClass !== null}
                        className="w-full py-2 bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/20 text-indigo-300 rounded-lg text-sm font-medium transition-all flex items-center justify-center gap-2 disabled:opacity-50"
                      >
                        {recordingClass === cls.id ? <><Loader2 className="h-4 w-4 animate-spin" /> Recording...</> : <><Mic className="h-4 w-4" /> Record Sample</>}
                      </button>
                    </motion.div>
                  ))}
                </AnimatePresence>
              </div>
            </div>
          </div>

          {/* SIDEBAR */}
          <div className="space-y-4">
            <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5">
              <h2 className="font-semibold text-white mb-4 flex items-center gap-2"><Brain className="h-4 w-4 text-indigo-400" /> Training</h2>
              {isTraining && (
                <div className="mb-4">
                  <div className="flex justify-between text-xs text-white/40 mb-1.5">
                    <span>Progress</span><span>{Math.round(trainingProgress)}%</span>
                  </div>
                  <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                    <motion.div className="h-full bg-indigo-500 rounded-full" animate={{ width: `${trainingProgress}%` }} transition={{ duration: 0.3 }} />
                  </div>
                </div>
              )}
              <button onClick={trainModel} disabled={isTraining || classes.length < 2}
                className="w-full py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2">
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
                {isPredicting ? <><Pause className="h-4 w-4" /> Stop</> : <><Play className="h-4 w-4" /> Listen & Predict</>}
              </button>
              <AnimatePresence>
                {predictions.length > 0 && (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4 space-y-2.5">
                    {predictions.map((pred, i) => (
                      <div key={i}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-white/70 font-medium">{pred.className}</span>
                          <span className={`font-semibold ${i === 0 ? "text-indigo-400" : "text-white/35"}`}>{pred.confidence.toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                          <motion.div className={`h-full rounded-full ${i === 0 ? "bg-indigo-500" : "bg-white/15"}`} animate={{ width: `${pred.confidence}%` }} transition={{ duration: 0.2 }} />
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
