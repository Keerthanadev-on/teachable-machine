import { Toaster } from "sonner";
import { Route, Switch } from "wouter";
import Home from "./pages/Home";
import Dashboard from "./pages/Dashboard";
import ImageTrainer from "./pages/ImageTrainer";
import SoundTrainer from "./pages/SoundTrainer";
import PoseTrainer from "./pages/PoseTrainer";

function Router() {
  return (
    <Switch>
      <Route path="/" component={Home} />
      <Route path="/dashboard" component={Dashboard} />
      <Route path="/trainer/:type/:projectId">
        {({ type, projectId }: any) => {
          if (type === "image") return <ImageTrainer projectId={Number(projectId)} />;
          if (type === "sound") return <SoundTrainer projectId={Number(projectId)} />;
          if (type === "pose") return <PoseTrainer projectId={Number(projectId)} />;
          return <div className="min-h-screen bg-[#0a0a0f] text-white flex items-center justify-center">Unknown trainer type</div>;
        }}
      </Route>
      <Route>
        <div className="min-h-screen bg-[#0a0a0f] text-white flex items-center justify-center">
          <div className="text-center">
            <p className="text-white/40 text-lg">Page not found</p>
            <a href="/" className="text-violet-400 text-sm mt-2 block hover:underline">← Back home</a>
          </div>
        </div>
      </Route>
    </Switch>
  );
}

export default function App() {
  return (
    <>
      <Toaster position="bottom-right" theme="dark" />
      <Router />
    </>
  );
}
