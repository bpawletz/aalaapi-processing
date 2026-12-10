import "./styles.css";
import { mountDashboard } from "./dashboard";
import { mountViewer } from "./viewer";

const app = document.getElementById("app")!;
const match = window.location.pathname.match(/^\/viewer\/([^/]+)$/);

if (match) {
  void mountViewer(app, decodeURIComponent(match[1]));
} else {
  mountDashboard(app);
}
