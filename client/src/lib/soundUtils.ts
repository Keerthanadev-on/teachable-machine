import * as tf from "@tensorflow/tfjs";

export interface AudioTrainingData {
  xs: tf.Tensor;
  ys: tf.Tensor;
}

/**
 * Extract audio features from a recording
 */
export async function extractAudioFeatures(audioBuffer: AudioBuffer): Promise<tf.Tensor> {
  return tf.tidy(() => {
    // Convert AudioBuffer to tensor
    const rawData = audioBuffer.getChannelData(0);
    const audioTensor = tf.tensor1d(rawData);

    // Normalize audio
    const mean = audioTensor.mean();
    const std = tf.sqrt(audioTensor.sub(mean).square().mean());
    const normalized = audioTensor.sub(mean).div(std.add(1e-7));

    // Pad or truncate to fixed size (4096 samples)
    const targetSize = 4096;
    let resized: tf.Tensor1D;

    if (normalized.shape[0] < targetSize) {
      // Pad with zeros
      const padding = targetSize - normalized.shape[0];
      const zeros = tf.zeros([padding]);
      resized = tf.concat1d([normalized.reshape([normalized.shape[0]]) as any, zeros]);
    } else {
      // Truncate
      resized = tf.slice(normalized.reshape([normalized.shape[0]]) as any, [0], [targetSize]) as tf.Tensor1D;
    }

    return resized;
  });
}

/**
 * Record audio from microphone
 */
export async function recordAudio(durationMs: number = 1000): Promise<AudioBuffer> {
  const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)();

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const mediaStreamAudioSourceNode = audioContext.createMediaStreamSource(stream);
  const scriptProcessorNode = audioContext.createScriptProcessor(4096, 1, 1);

  const audioChunks: Float32Array[] = [];

  return new Promise((resolve) => {
    scriptProcessorNode.addEventListener("audioprocess", (event: AudioProcessingEvent) => {
      audioChunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    });

    mediaStreamAudioSourceNode.connect(scriptProcessorNode);
    scriptProcessorNode.connect(audioContext.destination);

    setTimeout(() => {
      scriptProcessorNode.disconnect();
      mediaStreamAudioSourceNode.disconnect();
      stream.getTracks().forEach((track) => track.stop());

      // Combine chunks into single buffer
      const totalLength = audioChunks.reduce((sum, chunk) => sum + chunk.length, 0);
      const combinedBuffer = new Float32Array(totalLength);
      let offset = 0;

      for (const chunk of audioChunks) {
        combinedBuffer.set(chunk, offset);
        offset += chunk.length;
      }

      // Create AudioBuffer
      const audioBuffer = audioContext.createBuffer(1, combinedBuffer.length, audioContext.sampleRate);
      audioBuffer.getChannelData(0).set(combinedBuffer);

      resolve(audioBuffer);
    }, durationMs);
  });
}

/**
 * Create a neural network for audio classification
 */
export function createAudioClassificationModel(numClasses: number): tf.Sequential {
  return tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [4096],
        units: 256,
        activation: "relu",
      }),
      tf.layers.dropout({ rate: 0.5 }),
      tf.layers.dense({
        units: 128,
        activation: "relu",
      }),
      tf.layers.dropout({ rate: 0.3 }),
      tf.layers.dense({
        units: numClasses,
        activation: "softmax",
      }),
    ],
  });
}

/**
 * Train audio classification model
 */
export async function trainAudioModel(
  model: tf.Sequential,
  trainingData: AudioTrainingData[],
  epochs: number = 50,
  onEpochEnd?: (epoch: number, logs: any) => void
): Promise<void> {
  if (trainingData.length === 0) {
    throw new Error("No training data provided");
  }

  const xs = tf.concat(trainingData.map((d) => d.xs), 0);
  const ys = tf.concat(trainingData.map((d) => d.ys), 0);

  try {
    model.compile({
      optimizer: tf.train.adam(0.001),
      loss: "categoricalCrossentropy",
      metrics: ["accuracy"],
    });

    await model.fit(xs, ys, {
      epochs,
      batchSize: 16,
      validationSplit: 0.2,
      shuffle: true,
      callbacks: {
        onEpochEnd,
      },
    });
  } finally {
    xs.dispose();
    ys.dispose();
  }
}

/**
 * Predict audio class
 */
export async function predictAudio(
  audioBuffer: AudioBuffer,
  model: tf.Sequential,
  classNames: string[]
): Promise<Array<{ className: string; confidence: number }>> {
  const features = await extractAudioFeatures(audioBuffer);

  return tf.tidy(() => {
    const predictions = model.predict(features) as tf.Tensor;
    const probabilities = predictions.dataSync();

    const results = Array.from(probabilities)
      .map((prob, idx) => ({
        className: classNames[idx] || `Class ${idx}`,
        confidence: Number((prob * 100).toFixed(2)),
      }))
      .sort((a, b) => b.confidence - a.confidence);

    features.dispose();
    return results;
  });
}

/**
 * Convert audio buffer to blob for storage
 */
export async function audioBufferToBlob(audioBuffer: AudioBuffer): Promise<Blob> {
  const offlineContext = new OfflineAudioContext(
    audioBuffer.numberOfChannels,
    audioBuffer.length,
    audioBuffer.sampleRate
  );

  const source = offlineContext.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offlineContext.destination);
  source.start(0);

  const renderedBuffer = await offlineContext.startRendering();

  // Convert to WAV format
  const channelData = renderedBuffer.getChannelData(0);
  const wavData = encodeWAV(channelData, renderedBuffer.sampleRate);
  return new Blob([wavData], { type: "audio/wav" });
}

/**
 * Encode audio data as WAV format
 */
function encodeWAV(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset: number, string: string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return buffer;
}
