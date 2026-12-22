import { Canvas } from '../../canvas/Canvas.js';
import styles from './kit.module.css';

/**
 * The model drawn as a graph, for lessons that show it: the whole graph, without the app's canvas
 * buttons. Pieces the model file locks cannot be changed. Fills its cell, so give it room.
 *
 * @example <Split sizes={[2, 1]}><ModelCanvas /><Loss /></Split>
 */
export function ModelCanvas() {
  return (
    <div className={styles.canvas} data-testid="model-canvas">
      <Canvas bare />
    </div>
  );
}
