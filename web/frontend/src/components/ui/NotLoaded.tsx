interface Props {
  notebook: string;
}

/** Shown in a task card when its model file hasn't been created yet. */
export default function NotLoaded({ notebook }: Props) {
  return (
    <p className="muted small not-loaded">
      Model not loaded. Run the last cell of <code>{notebook}.ipynb</code> to save it, then restart the backend.
    </p>
  );
}
