import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgl";

// Initialize TensorFlow backend
tf.setBackend("webgl");

export interface TrainingData {
  xs: tf.Tensor;
  ys: tf.Tensor;
}

export interface ModelMetadata {
  classNames: string[];
  imageSize: number;
  timestamp: number;
}

/**
 * Extract features from an image using MobileNet
 */
export async function extractFeaturesFromImage(
  imageElement: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
  mobilenetModel: any
): Promise<tf.Tensor> {
  return tf.tidy(() => {
    // Convert image to tensor
    let imageTensor = tf.browser.fromPixels(imageElement);

    // Resize to 224x224 (MobileNet input size)
    imageTensor = tf.image.resizeBilinear(imageTensor, [224, 224]);

    // Normalize to [-1, 1]
    const normalized = tf.cast(imageTensor, "float32").div(tf.scalar(127.5)).sub(tf.scalar(1));

    // Get intermediate layer output (features)
    const intermediate = tf.model({
      inputs: mobilenetModel.inputs,
      outputs: mobilenetModel.getLayer("conv_pw_13_relu").output,
    });

    const features = intermediate.predict(tf.expandDims(normalized, 0)) as tf.Tensor;
    return features;
  });
}

/**
 * Load MobileNet model for feature extraction
 */
export async function loadMobileNetModel(): Promise<any> {
  try {
    const model = await tf.loadLayersModel(
      "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json"
    );
    return model;
  } catch (error) {
    console.error("Failed to load MobileNet model:", error);
    throw error;
  }
}

/**
 * Create a simple neural network for classification
 */
export function createClassificationModel(numClasses: number): tf.Sequential {
  return tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [1024], // MobileNet feature size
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
 * Train the classification model
 */
export async function trainClassificationModel(
  model: tf.Sequential,
  trainingData: TrainingData[],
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
 * Make predictions on an image
 */
export async function predictImage(
  imageElement: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
  mobilenetModel: any,
  classificationModel: tf.Sequential,
  classNames: string[]
): Promise<Array<{ className: string; confidence: number }>> {
  const features = await extractFeaturesFromImage(imageElement, mobilenetModel);
  return tf.tidy(() => {
    const predictions = classificationModel.predict(features) as tf.Tensor;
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
 * Save model to JSON format
 */
export async function saveModelToJSON(
  model: tf.Sequential,
  metadata: ModelMetadata
): Promise<{ modelJSON: any; metadata: ModelMetadata }> {
  const modelJSON = await model.toJSON();
  return { modelJSON, metadata };
}

/**
 * Load model from JSON format
 */
export async function loadModelFromJSON(
  modelJSON: any,
  metadata: ModelMetadata
): Promise<tf.Sequential> {
  const model = await tf.loadLayersModel(
    tf.io.fromMemory(modelJSON as tf.io.ModelJSON)
  ) as tf.Sequential;
  return model;
}

/**
 * Convert model to downloadable blob
 */
export function modelToBlob(modelData: { modelJSON: any; metadata: ModelMetadata }): Blob {
  const json = JSON.stringify(modelData);
  return new Blob([json], { type: "application/json" });
}

/**
 * Parse model from blob
 */
export async function blobToModel(blob: Blob): Promise<{ modelJSON: any; metadata: ModelMetadata }> {
  const text = await blob.text();
  return JSON.parse(text);
}

/**
 * Create one-hot encoded labels
 */
export function createOneHotLabels(classIndex: number, numClasses: number): number[] {
  const labels = new Array(numClasses).fill(0);
  labels[classIndex] = 1;
  return labels;
}

/**
 * Load image from URL
 */
export async function loadImageFromUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image from ${url}`));
    img.src = url;
  });
}

/**
 * Convert canvas to blob
 */
export async function canvasToBlob(canvas: HTMLCanvasElement, type: string = "image/jpeg"): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("Failed to convert canvas to blob"));
        }
      },
      type,
      0.9
    );
  });
}
