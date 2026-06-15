import * as tf from "@tensorflow/tfjs";
import * as poseDetection from "@tensorflow-models/pose-detection";

export interface PoseTrainingData {
  xs: tf.Tensor;
  ys: tf.Tensor;
}

export interface Pose {
  keypoints: Array<{ x: number; y: number; score: number }>;
  score: number;
}

/**
 * Load pose detection model (MoveNet)
 */
export async function loadPoseModel(): Promise<any> {
  try {
    const detector = await poseDetection.createDetector(
      poseDetection.SupportedModels.MoveNet,
      {
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
      }
    );
    return detector;
  } catch (error) {
    console.error("Failed to load pose model:", error);
    throw error;
  }
}

/**
 * Extract pose keypoints as features
 */
export function extractPoseFeatures(pose: Pose): tf.Tensor {
  return tf.tidy(() => {
    // Flatten keypoints into a single vector
    const features: number[] = [];

    for (const keypoint of pose.keypoints) {
      features.push(keypoint.x);
      features.push(keypoint.y);
      features.push(keypoint.score);
    }

    return tf.tensor1d(features);
  });
}

/**
 * Detect pose from video frame
 */
export async function detectPose(
  videoElement: HTMLVideoElement,
  detector: any
): Promise<Pose | null> {
  try {
    const poses = await detector.estimatePoses(videoElement);
    if (poses && poses.length > 0) {
      return poses[0];
    }
    return null;
  } catch (error) {
    console.error("Pose detection error:", error);
    return null;
  }
}

/**
 * Create neural network for pose classification
 */
export function createPoseClassificationModel(numClasses: number): tf.Sequential {
  // MoveNet produces 17 keypoints with x, y, score = 51 features
  const inputSize = 51;

  return tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [inputSize],
        units: 128,
        activation: "relu",
      }),
      tf.layers.dropout({ rate: 0.4 }),
      tf.layers.dense({
        units: 64,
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
 * Train pose classification model
 */
export async function trainPoseModel(
  model: tf.Sequential,
  trainingData: PoseTrainingData[],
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
 * Predict pose class
 */
export async function predictPose(
  pose: Pose,
  model: tf.Sequential,
  classNames: string[]
): Promise<Array<{ className: string; confidence: number }>> {
  const features = extractPoseFeatures(pose);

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
 * Draw pose on canvas
 */
export function drawPose(
  canvas: HTMLCanvasElement,
  pose: Pose,
  videoWidth: number,
  videoHeight: number
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Draw keypoints
  for (const keypoint of pose.keypoints) {
    if (keypoint.score > 0.3) {
      ctx.fillStyle = "rgb(255, 0, 0)";
      ctx.beginPath();
      ctx.arc(keypoint.x, keypoint.y, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  // Draw skeleton connections
  const adjacentKeyPoints = [
    [5, 6],
    [5, 7],
    [7, 9],
    [6, 8],
    [8, 10],
    [5, 11],
    [6, 12],
    [11, 12],
    [11, 13],
    [13, 15],
    [12, 14],
    [14, 16],
  ];

  ctx.strokeStyle = "rgb(0, 255, 0)";
  ctx.lineWidth = 2;

  for (const [start, end] of adjacentKeyPoints) {
    const startKeypoint = pose.keypoints[start];
    const endKeypoint = pose.keypoints[end];

    if (startKeypoint.score > 0.3 && endKeypoint.score > 0.3) {
      ctx.beginPath();
      ctx.moveTo(startKeypoint.x, startKeypoint.y);
      ctx.lineTo(endKeypoint.x, endKeypoint.y);
      ctx.stroke();
    }
  }
}
