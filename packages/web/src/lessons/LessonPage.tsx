import { Component, useEffect, type ReactNode } from 'react';
import appStyles from '../App.module.css';
import { useEditShortcuts } from '../canvas/actions.js';
import { useLayoutMode } from '../layout/useLayoutMode.js';
import { LANDING_HASH } from '../routes/lectureRoute.js';
import { applyThemePref, readThemePref } from '../themePref.js';
import { useLessonStore } from './session.js';
import styles from './LessonPage.module.css';

export const CRASHED = 'This lesson stopped because of an error.';

function Message({ text }: { text: string }) {
  return (
    <div className={styles.message} role="alert" data-testid="lesson-message">
      <p>{text}</p>
      <a href={LANDING_HASH}>All lectures</a>
    </div>
  );
}

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  override state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  override render() {
    return this.state.failed ? <Message text={CRASHED} /> : this.props.children;
  }
}

/**
 * Undo and redo, as on the canvas. Mounted beside a lesson's view, so the keys are dead on every
 * other lesson page (loading, unknown, invalid, failed, crashed), where the store holds work
 * nobody can see.
 */
function Shortcuts(): null {
  useEditShortcuts();
  return null;
}

/** The app's theme toggle is not on the page: still follow the system theme while open. */
function useSystemTheme(): void {
  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => {
      if (readThemePref() === 'system') applyThemePref('system');
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
}

/** The page at `#/lesson/<slug>`, in place of the app grid. */
export function LessonPage({ slug, notice }: { slug: string; notice: string }) {
  const mode = useLayoutMode();
  const current = useLessonStore((s) => s.current);
  useSystemTheme();
  const lesson = current?.slug === slug ? current : null;
  let body: ReactNode;
  if (lesson?.status === 'ready') {
    const View = lesson.lesson.view;
    body = (
      <Boundary key={lesson.key}>
        <Shortcuts />
        <View />
      </Boundary>
    );
  } else if (lesson?.status === 'failed') {
    body = <Message text={lesson.message} />;
  } else {
    body = (
      <div className={styles.message} role="status">
        Loading…
      </div>
    );
  }
  return (
    <>
      <main
        className={styles.page}
        data-layout={mode}
        data-testid="lesson"
        aria-label={lesson?.status === 'ready' ? lesson.lesson.title : undefined}
      >
        {body}
      </main>
      <div
        className={appStyles.notice}
        data-active={mode === 'notice'}
        role="status"
        data-testid="narrow-notice"
      >
        {notice}
      </div>
    </>
  );
}
