/** Lets the product tour open or close UI that lives inside other components (e.g. the model menu). */
export type TourAction = "open-model-menu" | "close-model-menu";

const listeners = new Set<(action: TourAction) => void>();

export function emitTour(action: TourAction): void {
  listeners.forEach((fn) => fn(action));
}

export function onTourAction(fn: (action: TourAction) => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}
