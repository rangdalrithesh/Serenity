import {
  SUPPORT_DISCLAIMER,
  getVisibleSupportResources,
} from '../../config/supportResources';

export function SupportDisclaimer({ className = '' }: { className?: string }) {
  const visibleResources = getVisibleSupportResources();

  return (
    <div
      className={`rounded-2xl border border-slate-200 dark:border-slate-700/60 bg-slate-100/90 dark:bg-slate-900/70 px-4 py-3 text-[11px] text-slate-700 dark:text-slate-300 shadow-soft ${className}`}
      role="note"
      aria-label="Wellness tool disclaimer and support resources"
    >
      <p className="font-medium text-slate-800 dark:text-slate-100">
        {SUPPORT_DISCLAIMER.notice}
      </p>
      <p className="mt-1 text-slate-600 dark:text-slate-300">
        {SUPPORT_DISCLAIMER.distressPrompt}
      </p>
      <ol className="mt-1.5 list-decimal space-y-0.5 pl-4 text-slate-600 dark:text-slate-300">
        {visibleResources.map((item) => (
          <li key={item.label}>
            <span className="font-medium text-slate-800 dark:text-slate-200">
              {item.label}:
            </span>{' '}
            {item.contact}
          </li>
        ))}
      </ol>
    </div>
  );
}
