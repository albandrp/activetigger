import { FC, useEffect, useMemo, useState } from 'react';
import { Modal } from 'react-bootstrap';
import { useParams } from 'react-router-dom';

import { ImageThumbnailImagexp } from '../components/ImageThumbnailImagexp';
import {
  useComputeDeduplication,
  useGetDeduplication,
  useSetDeduplicationThreshold,
  useValidateDeduplication,
} from '../core/api';
import { useAppContext } from '../core/useAppContext';
import { DEDUPLICATION_LABEL, DeduplicationGroupModel, DeduplicationMemberModel } from '../types';

const GROUPS_PER_PAGE = 20;
const DEFAULT_THRESHOLD = 0.6;
const MIN_THRESHOLD = 0.3;
const MAX_THRESHOLD = 0.99;
const PRESETS = [0.45, 0.6, 0.9];

const DATASET_BADGE: Record<DeduplicationMemberModel['dataset'], string> = {
  train: 'bg-secondary',
  valid: 'bg-info text-dark',
  test: 'bg-warning text-dark',
};

/** Similarity between members a and b of a group (null if unknown) */
const similarity = (g: DeduplicationGroupModel, a: number, b: number): number | null => {
  const sims = g.similarities || [];
  if (sims[a]?.[b] !== undefined) return sims[a][b];
  if (sims[b]?.[a] !== undefined) return sims[b][a];
  return null;
};

/**
 * Automatic deduplication: in every group, keep the first train image and
 * exclude all the other images
 */
const automaticSelection = (groups: DeduplicationGroupModel[]) => {
  const ids = new Set<string>();
  groups.forEach((g) => {
    const kept = g.members.find((m) => m.dataset === 'train');
    g.members.filter((m) => m !== kept).forEach((m) => ids.add(m.id));
  });
  return ids;
};

/**
 * Explore → Deduplication (image projects), for the current scheme.
 * The SSCD scan of the project runs once; each scheme then groups the images
 * at its own threshold, instantly. Validating creates the label
 * exclude_for_deduplication in the current scheme and annotates the selected
 * images with it. One-shot: while the label exists, the page only shows the
 * groups; deleting the label allows a new deduplication.
 */
export const DeduplicationPage: FC = () => {
  const { projectName } = useParams();
  const projectSlug = projectName || null;
  const {
    appContext: { currentProject, currentScheme, reFetchCurrentProject },
  } = useAppContext();
  const scheme = currentScheme || null;

  const { computeDeduplication } = useComputeDeduplication(projectSlug);
  const { deduplication, reFetchDeduplication } = useGetDeduplication(projectSlug, scheme);
  const { setDeduplicationThreshold } = useSetDeduplicationThreshold(projectSlug, scheme);
  const { validateDeduplication } = useValidateDeduplication(projectSlug, scheme);

  const state = currentProject?.imagemodels?.deduplication;
  const scanned = !!state?.available;
  const training = Object.values(state?.training || {});
  const computing = training.length > 0;
  const progress = training[0]?.progress?.progress;
  const schemeKind = scheme ? currentProject?.schemes.available[scheme]?.kind : undefined;

  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  // images excluded in this page, not validated yet
  const [marked, setMarked] = useState<Set<string>>(new Set());
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [page, setPage] = useState(0);
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);

  // a scan finished or started: reload the groups
  useEffect(() => {
    reFetchDeduplication();
  }, [scanned, computing, reFetchDeduplication]);

  const groups = useMemo(() => deduplication?.groups || [], [deduplication]);
  // the label exclude_for_deduplication exists: the scheme is deduplicated
  const done = !!deduplication?.locked;
  const schemeThreshold = deduplication?.threshold ?? null;
  // images labelled exclude_for_deduplication in the scheme
  const validated = useMemo(() => new Set(deduplication?.excluded || []), [deduplication]);

  // start from the scheme threshold and the automatic suggestion
  useEffect(() => {
    setThreshold(schemeThreshold ?? DEFAULT_THRESHOLD);
    setMarked(done ? new Set() : automaticSelection(groups));
    setExpanded(new Set());
    setPage(0);
  }, [groups, done, schemeThreshold]);

  const isExcluded = (id: string) => (done ? validated.has(id) : marked.has(id));

  const toggle = (id: string) => {
    if (done) return; // deduplicated: the page only shows the groups
    setMarked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const keepAll = () => setMarked(new Set());
  const automatic = () => setMarked(automaticSelection(groups));

  const roundedThreshold = Number(threshold.toFixed(2));

  const scan = async () => {
    if (!scheme) return;
    setBusy(true);
    // deduplicated scheme: keep its threshold, only (re)scan the project
    if (done) await computeDeduplication();
    else await computeDeduplication(scheme, roundedThreshold);
    setBusy(false);
    if (reFetchCurrentProject) reFetchCurrentProject();
  };

  const group = async () => {
    setBusy(true);
    await setDeduplicationThreshold(roundedThreshold);
    setBusy(false);
    reFetchDeduplication();
  };

  const validate = async () => {
    setBusy(true);
    await validateDeduplication([...marked]);
    setBusy(false);
    setConfirm(false);
    reFetchDeduplication();
    if (reFetchCurrentProject) reFetchCurrentProject();
  };

  const toggleExpanded = (groupId: number) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      return next;
    });

  if (schemeKind !== 'multiclass' && schemeKind !== 'multilabel') {
    return (
      <div className="text-muted mt-3">
        Select a multiclass or multilabel scheme to deduplicate its images.
      </div>
    );
  }

  const nPages = Math.max(1, Math.ceil(groups.length / GROUPS_PER_PAGE));
  const pageGroups = groups.slice(page * GROUPS_PER_PAGE, (page + 1) * GROUPS_PER_PAGE);

  const renderMember = (g: DeduplicationGroupModel, index: number, keptIndex: number) => {
    const m = g.members[index];
    const excluded = isExcluded(m.id);
    const sim = index === keptIndex ? null : similarity(g, keptIndex, index);
    return (
      <button
        key={m.id}
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          toggle(m.id);
        }}
        className={`btn p-1 text-center border ${excluded ? 'border-danger border-2' : 'border-success'}`}
        style={{
          width: 172,
          opacity: excluded ? 0.55 : 1,
          cursor: done ? 'default' : undefined,
        }}
        title={done ? m.id : `${m.id} — click to ${excluded ? 'keep' : 'exclude'}`}
      >
        <ImageThumbnailImagexp
          projectSlug={projectSlug || ''}
          elementId={m.id}
          maxWidth={160}
          maxHeight={120}
        />
        <div className="d-flex justify-content-between align-items-center mt-1">
          <span className={`badge ${DATASET_BADGE[m.dataset]}`}>{m.dataset}</span>
          {sim !== null && (
            <span className="small text-muted" title="Similarity to the kept image">
              {sim.toFixed(2)}
            </span>
          )}
        </div>
        <div className="small text-truncate" style={{ maxWidth: 160 }}>
          {m.id}
        </div>
        <div className={`small fw-bold ${excluded ? 'text-danger' : 'text-success'}`}>
          {excluded ? 'Excluded' : 'Kept'}
        </div>
      </button>
    );
  };

  return (
    <div className="mt-3">
      <div className="small mb-2">
        Deduplication of the scheme <b>{scheme}</b>. Each scheme has its own threshold and its own
        excluded images.
      </div>

      <div className="border rounded p-3 mb-3">
        <div className="fw-bold mb-1">Similarity threshold</div>
        <div className="small text-muted mb-2">
          Lower values catch looser matches (crops, edits) but also more false positives; higher
          values only catch almost identical copies.
        </div>
        <div className="d-flex align-items-center gap-3">
          <input
            type="range"
            className="form-range flex-grow-1"
            min={MIN_THRESHOLD}
            max={MAX_THRESHOLD}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            aria-label="Similarity threshold"
            disabled={computing || done}
          />
          <span className="fw-bold font-monospace">{threshold.toFixed(2)}</span>
        </div>
        <div className="d-flex flex-wrap gap-2 mb-2">
          {PRESETS.map((p) => (
            <button
              key={p}
              type="button"
              className={`btn btn-sm ${Math.abs(p - threshold) < 1e-9 ? 'btn-secondary' : 'btn-outline-secondary'}`}
              onClick={() => setThreshold(p)}
              disabled={computing || done}
            >
              {p.toFixed(2)}
              {p === DEFAULT_THRESHOLD ? ' (default)' : ''}
            </button>
          ))}
        </div>
        {done && (
          <div className="alert alert-secondary small mb-2">
            You already deduplicated this scheme
            {schemeThreshold !== null ? ` at ${schemeThreshold.toFixed(2)}` : ''}. If you want to
            try another deduplication, first delete the label <b>{DEDUPLICATION_LABEL}</b> (its
            images will then have no label in this scheme).
          </div>
        )}
        {!scanned && (
          <button className="btn btn-primary" onClick={scan} disabled={busy || computing}>
            Scan train vs test/validation
          </button>
        )}
        {scanned && !done && (
          <button className="btn btn-primary" onClick={group} disabled={busy || computing}>
            {schemeThreshold === null
              ? `Group images at ${threshold.toFixed(2)}`
              : `Update groups at ${threshold.toFixed(2)}`}
          </button>
        )}
      </div>

      {computing && (
        <div className="alert alert-info small">
          Scanning the images
          {progress !== undefined && progress !== null ? ` (${Math.round(progress)}%)` : ''}…
        </div>
      )}

      {scanned && !computing && schemeThreshold !== null && (
        <>
          <div className="mb-2">
            <b>{groups.length}</b> group{groups.length !== 1 ? 's' : ''} of similar images across
            the train set and the test/validation set(s) (similarity ≥ {schemeThreshold.toFixed(2)}
            ).
          </div>
          <div className="small text-muted mb-2">
            {done
              ? 'Each group shows the kept image and the image most different from it; click a group to see all its images.'
              : 'Click an image to keep or exclude it. Each group shows the kept image and the image most different from it; click a group to see all its images.'}
          </div>

          {groups.length > 0 && !done && (
            <div className="d-flex flex-wrap align-items-center gap-2 mb-3">
              <button
                className="btn btn-sm btn-outline-secondary"
                onClick={keepAll}
                disabled={busy}
              >
                Keep all
              </button>
              <button
                className="btn btn-sm btn-outline-secondary"
                onClick={automatic}
                disabled={busy}
              >
                Automatic deduplication
              </button>
              <button
                className="btn btn-sm btn-primary"
                onClick={() => setConfirm(true)}
                disabled={busy || marked.size === 0}
              >
                Validate ({marked.size} to exclude)
              </button>
            </div>
          )}

          {pageGroups.map((g) => {
            const n = g.members.length;
            // the kept image shown first: first kept member, else the first one
            const kept = g.members.findIndex((m) => !isExcluded(m.id));
            const keptIndex = kept === -1 ? 0 : kept;
            // the image most different from it
            let farIndex = keptIndex === n - 1 ? 0 : n - 1;
            let farSim = Infinity;
            g.members.forEach((_, i) => {
              if (i === keptIndex) return;
              const sim = similarity(g, keptIndex, i);
              if (sim !== null && sim < farSim) {
                farSim = sim;
                farIndex = i;
              }
            });
            const open = expanded.has(g.group_id) || n <= 2;
            const shown = open
              ? [keptIndex, ...g.members.map((_, i) => i).filter((i) => i !== keptIndex)]
              : [keptIndex, farIndex];
            return (
              <div
                key={g.group_id}
                className="border rounded p-2 mb-2"
                onClick={() => n > 2 && toggleExpanded(g.group_id)}
                style={{ cursor: n > 2 ? 'pointer' : undefined }}
              >
                <div className="small text-muted mb-1">
                  Group {g.group_id + 1} · {n} images · max similarity {g.max_similarity.toFixed(2)}
                  {n > 2 && (
                    <span className="ms-2 text-primary">
                      {open ? 'Hide ▴' : `Show all ${n} images ▾`}
                    </span>
                  )}
                </div>
                <div className="d-flex flex-wrap gap-3">
                  {shown.map((i) => renderMember(g, i, keptIndex))}
                </div>
              </div>
            );
          })}

          {nPages > 1 && (
            <div className="d-flex justify-content-center align-items-center gap-2 mt-2">
              <button
                className="btn btn-sm btn-outline-secondary"
                disabled={page === 0}
                onClick={() => setPage((p) => p - 1)}
              >
                Previous
              </button>
              <span className="small">
                Page {page + 1} / {nPages}
              </span>
              <button
                className="btn btn-sm btn-outline-secondary"
                disabled={page >= nPages - 1}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          )}
        </>
      )}

      <Modal show={confirm} onHide={() => setConfirm(false)}>
        <Modal.Header closeButton>
          <Modal.Title>Validate the deduplication</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <p>
            <b>{marked.size}</b> image{marked.size !== 1 ? 's' : ''} will be excluded from training
            and evaluation.
          </p>
          <p>
            A label <b>{DEDUPLICATION_LABEL}</b> will be created in the scheme <b>{scheme}</b>, and
            these images will be annotated with it, in this scheme only. This label is selected by
            default in <b>Labels to ignore</b> when a model is created.
          </p>
          <div className="alert alert-warning small mb-0">
            The deduplication is one-shot: afterwards, this tab only shows the groups. To use an
            excluded image again, change its label in the Annotate tab. To deduplicate again, delete
            the label <b>{DEDUPLICATION_LABEL}</b>.
          </div>
        </Modal.Body>
        <Modal.Footer>
          <button className="btn btn-outline-secondary" onClick={() => setConfirm(false)}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={validate} disabled={busy}>
            Validate
          </button>
        </Modal.Footer>
      </Modal>
    </div>
  );
};
