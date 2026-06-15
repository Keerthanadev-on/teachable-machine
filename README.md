# 🧠 Teachable Machine

A browser-based AI training app inspired by Google's Teachable Machine. Train custom machine learning models using your webcam or microphone — no coding required, no backend, runs entirely in your browser.

**Live Demo:** https://teachable-machine-gk.netlify.app

---

## ✨ Features

- **Image Classification** — Train a model to recognize objects, hand signs, facial expressions, or scenes using your webcam
- **Sound Recognition** — Record short audio clips to detect words, claps, whistles, or any repeatable sound
- **Pose Detection** — Capture body poses and gestures using MoveNet's 17-keypoint skeleton tracking
- **In-browser ML** — All training and inference runs locally via TensorFlow.js. Your data never leaves your device
- **Transfer Learning** — Powered by MobileNet, so you only need a few dozen samples to get accurate results
- **Export Model** — Download your trained model as JSON to use anywhere TensorFlow.js runs
- **Project Dashboard** — Create and manage multiple training projects

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Framework | React 19 + TypeScript |
| Build tool | Vite 7 |
| Styling | Tailwind CSS v4 |
| ML | TensorFlow.js + MobileNet + MoveNet |
| Routing | Wouter |
| Animations | Framer Motion |
| Notifications | Sonner |
| Deployment | Netlify |

---

## 🚀 Getting Started

### Prerequisites
- Node.js 18+
- npm

### Run locally

```bash
# Clone the repo
git clone https://github.com/Keerthanadev-on/teachable-machine.git
cd teachable-machine

# Install dependencies
npm install

# Start dev server
npm run dev
```

Then open http://localhost:5173 in your browser.

### Build for production

```bash
npm run build
```

Output goes to the `dist/` folder.

---

## 📖 How to Use

1. **Create a project** — Choose Image, Sound, or Pose from the dashboard
2. **Add classes** — Name what you want to recognize (e.g. "Thumbs Up", "Thumbs Down")
3. **Collect samples** — Use your webcam or mic to record examples for each class
4. **Train** — Hit the Train button and watch the model learn in seconds
5. **Test live** — See real-time predictions from your webcam or mic
6. **Export** — Download your trained model as JSON to reuse elsewhere

---

## 📁 Project Structure

```
├── client/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Home.tsx          # Landing page
│   │   │   ├── Dashboard.tsx     # Project manager
│   │   │   ├── ImageTrainer.tsx  # Image classification trainer
│   │   │   ├── SoundTrainer.tsx  # Sound recognition trainer
│   │   │   └── PoseTrainer.tsx   # Pose detection trainer
│   │   ├── lib/
│   │   │   ├── mlUtils.ts        # TensorFlow.js helpers
│   │   │   ├── poseUtils.ts      # MoveNet pose utilities
│   │   │   ├── soundUtils.ts     # Audio processing
│   │   │   └── storage.ts        # localStorage helpers
│   │   └── components/           # Reusable UI components
│   └── public/
├── shared/                        # Shared types
├── vite.config.ts
└── netlify.toml
```

---

## ⚙️ Deployment

This project is configured for Netlify. Push to GitHub and connect the repo — Netlify will auto-detect `netlify.toml` and build automatically.

```toml
[build]
  command = "npm install && npm run build"
  publish = "dist"
```

---

## 📄 License

MIT
