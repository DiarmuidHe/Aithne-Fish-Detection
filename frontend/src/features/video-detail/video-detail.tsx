import * as React from 'react';
import { useSearchParams } from 'react-router';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import {
  annotateVideo,
  isAnnotating,
  fetchSourceSession,
  fetchVideo,
  generateFishClips,
  startProcessing,
} from '@/api/videos';
import type { Video } from '@/api/types';
import { Button } from '@/components/base/button';
import {
  EmptyState,
  LoadingBar,
  PanelError,
  Skeleton,
  StatusText,
} from '@/components/base/feedback';
import { Confirm, Hint } from '@/components/base/popups';
import { TabBar, TabPanel } from '@/components/base/tabs';
import { useToast } from '@/components/base/toast';
import { CloseIcon, ExpandIcon, ShrinkIcon } from '@/icons';
import { useConditionalPoll } from '@/hooks/use-poll';
import { formatDateTime, formatDuration } from '@/lib/format';
import { ProcessingDialog } from '@/features/library/processing-dialog';

import { AnalyticsTab } from './analytics-tab';
import { AnnotatedTab } from './annotated-tab';
import { ClipsTab } from './clips-tab';
import { CvatDevPanel } from './cvat-dev-panel';
import { SummaryTab } from './summary-tab';
import { TracksTab } from './tracks-tab';
import styles from './detail.module.css';

const TABS = ['summary', 'tracks', 'analytics', 'annotated', 'clips'] as const;
type TabName = (typeof TABS)[number];

export function VideoDetail({
  videoId,
  onClose,
  onDelete,
  deleting,
  expanded = false,
  filtersApplied,
}: {
  videoId?: string;
  onClose: () => void;
  /** Asks before deleting; the library owns the question and what follows. */
  onDelete: (video: Video) => void;
  deleting: boolean;
  /** The recording has the whole page rather than the pane beside the list. */
  expanded?: boolean;
  filtersApplied: boolean;
}) {
  const [params, setParams] = useSearchParams();
  const queryClient = useQueryClient();
  const toast = useToast();
  const [confirmAnnotate, setConfirmAnnotate] = React.useState(false);
  const [chooseModel, setChooseModel] = React.useState(false);

  const rawTab = params.get('tab');
  const tab: TabName = TABS.includes(rawTab as TabName) ? (rawTab as TabName) : 'summary';

  const video = useQuery({
    queryKey: ['video', videoId],
    queryFn: () => fetchVideo(videoId as string),
    enabled: Boolean(videoId),
  });

  // Where the footage came from, for a recording of a live session.
  const sourceSession = useQuery({
    queryKey: ['video-source-session', videoId],
    queryFn: () => fetchSourceSession(videoId as string),
    enabled: Boolean(videoId) && video.data?.is_live_recording === true,
    retry: false,
  });

  const active =
    video.data !== undefined &&
    ['queued', 'processing'].includes(video.data.processing_status);
  const annotating = video.data !== undefined && isAnnotating(video.data);
  const interval = useConditionalPoll(active || annotating);

  React.useEffect(() => {
    if (interval === false || !videoId) return;
    const timer = window.setInterval(() => {
      void queryClient.invalidateQueries({ queryKey: ['video', videoId] });
    }, interval);
    return () => window.clearInterval(timer);
  }, [interval, queryClient, videoId]);

  const process = useMutation({
    mutationFn: (modelId: string) => startProcessing(videoId as string, modelId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['video', videoId] });
      void queryClient.invalidateQueries({ queryKey: ['videos'] });
      toast.add({ title: 'Processing job queued', type: 'success' });
    },
    onError: (error) => toast.add({ title: 'Could not queue', description: text(error), type: 'error' }),
  });

  const annotate = useMutation({
    mutationFn: () => annotateVideo(videoId as string),
    onSuccess: (result) => {
      void queryClient.invalidateQueries({ queryKey: ['video', videoId] });
      void queryClient.invalidateQueries({ queryKey: ['videos'] });
      setParams((current) => {
        const next = new URLSearchParams(current);
        next.set('tab', 'annotated');
        return next;
      });
      toast.add({
        title: 'url' in result ? 'Annotated video is ready' : 'Drawing the annotated video',
        type: 'success',
      });
    },
    onError: (error) => toast.add({ title: 'Annotation failed', description: text(error), type: 'error' }),
  });

  const clips = useMutation({
    mutationFn: () => generateFishClips(videoId as string),
    onSuccess: (created) => {
      void queryClient.invalidateQueries({ queryKey: ['fish-clips', videoId] });
      void queryClient.invalidateQueries({ queryKey: ['videos'] });
      toast.add({
        title: created.length
          ? `${created.length} fish clips ready`
          : 'No accepted fish tracks to clip',
        type: 'success',
      });
    },
    onError: (error) => toast.add({ title: 'Clips failed', description: text(error), type: 'error' }),
  });

  if (!videoId) {
    return (
      <EmptyState
        title="Select a video"
        body={
          filtersApplied
            ? 'Choose a video from the filtered list to process it, review its tracks, or create an annotated copy.'
            : 'Choose a video from the library to process it, review its tracks, or create an annotated copy.'
        }
      />
    );
  }

  if (video.isLoading) {
    return (
      <div className={styles.detail}>
        <div className={styles.header}>
          <Skeleton width="45%" height={18} />
          <Skeleton width="70%" height={12} />
          <div className={styles.actions}>
            <Skeleton width={120} height={26} radius={5} />
            <Skeleton width={150} height={26} radius={5} />
          </div>
        </div>
        <div className={styles.panel}>
          <Skeleton height={96} radius={6} />
          <Skeleton height={140} radius={6} />
        </div>
      </div>
    );
  }

  if (video.isError || !video.data) {
    return (
      <div className={styles.panel}>
        <PanelError
          title="This video did not load"
          message={text(video.error)}
          onRetry={() => void video.refetch()}
        />
      </div>
    );
  }

  const data = video.data;
  const jobId = data.latest_job?.id;
  const completed = data.processing_status === 'completed';
  const jobError =
    data.latest_job?.status === 'failed' ? data.latest_job.error_message : null;

  return (
    <div className={styles.detail} data-expanded={expanded ? '' : undefined}>
      <div className={styles.header}>
        <div className={styles.titleRow}>
          <Hint content={data.original_filename}>
            <h2 className={styles.title}>{data.original_filename}</h2>
          </Hint>
          <StatusText status={data.processing_status} />
          <Button variant="quiet" iconOnly aria-label="Close this video" onClick={onClose}>
            <CloseIcon />
          </Button>
        </div>

        <div className={styles.meta}>
          <span>{formatDateTime(data.created_at)}</span>
          {data.camera_id ? <span>{data.camera_id}</span> : null}
          {data.duration_seconds ? <span>{formatDuration(data.duration_seconds)}</span> : null}
        </div>

        {data.is_live_recording ? (
          <p className={styles.meta}>
            Recorded live from {sourceSession.data?.source_label ?? data.camera_id ?? 'a camera'}
            {sourceSession.data?.started_at
              ? `, monitored from ${formatDateTime(sourceSession.data.started_at)}`
              : ''}
            . Its detections came from the live session, so they are ready to review and
            annotate here.
          </p>
        ) : null}

        {active ? (
          <div className={styles.callout} aria-live="polite">
            <p>
              {data.processing_status === 'queued'
                ? 'Waiting for a worker. This updates automatically; you can leave the page open.'
                : `${data.model_name} is processing this video. This updates automatically.`}
            </p>
            <LoadingBar
              label={
                data.processing_status === 'queued' ? 'Waiting for a worker' : 'Processing'
              }
            />
          </div>
        ) : null}

        {jobError ? (
          <p className={`${styles.callout} ${styles.calloutError}`} role="alert">
            Processing did not complete. {jobError}
          </p>
        ) : null}

        <CvatDevPanel videoId={videoId} />

        <div className={styles.actions}>
          <Button
            // A finished run is replaced by running again, so it stops being the main action.
            variant={completed ? 'default' : 'primary'}
            size="small"
            disabled={active || process.isPending}
            onClick={() => setChooseModel(true)}
          >
            {processLabel(data.processing_status)}
          </Button>
          {completed ? (
            <>
              <Button
                size="small"
                disabled={annotate.isPending || annotating}
                onClick={() => (data.annotated_at ? setConfirmAnnotate(true) : annotate.mutate())}
              >
                {annotate.isPending || annotating
                  ? 'Generating…'
                  : data.annotated_at
                    ? 'Regenerate annotated video'
                    : 'Generate annotated video'}
              </Button>
              <Button size="small" disabled={clips.isPending} onClick={() => clips.mutate()}>
                {clips.isPending ? 'Cutting clips…' : 'Generate fish clips'}
              </Button>
            </>
          ) : null}
          <Button
            variant="danger"
            size="small"
            disabled={deleting || data.processing_status === 'processing'}
            onClick={() => onDelete(data)}
          >
            {deleting ? 'Deleting…' : 'Delete'}
          </Button>
        </div>
      </div>

      <TabBar
        label="Video detail"
        value={tab}
        onValueChange={(next) =>
          setParams((current) => {
            const params = new URLSearchParams(current);
            params.set('tab', next);
            return params;
          })
        }
        actions={
          <Button
            aria-label={expanded ? 'Exit full page' : 'Expand to full page'}
            title={expanded ? 'Exit full page' : 'Expand to full page'}
            variant="quiet"
            size="small"
            onClick={() =>
              setParams((current) => {
                const params = new URLSearchParams(current);
                if (expanded) params.delete('expanded');
                else params.set('expanded', '1');
                return params;
              })
            }
          >
            {expanded ? <ShrinkIcon /> : <ExpandIcon />}
            <span className={styles.expandLabel}>{expanded ? 'Exit full page' : 'Expand'}</span>
          </Button>
        }
        tabs={[
          { value: 'summary', label: 'Summary' },
          { value: 'tracks', label: 'Tracks', disabled: !completed },
          { value: 'analytics', label: 'Analytics', disabled: !completed },
          { value: 'annotated', label: 'Annotated', disabled: !completed },
          { value: 'clips', label: 'Clips', disabled: !completed },
        ]}
      >
        <TabPanel value="summary">
          <SummaryTab video={data} />
        </TabPanel>
        <TabPanel value="tracks">
          {completed ? <TracksTab videoId={videoId} fps={data.fps} jobId={jobId} /> : null}
        </TabPanel>
        <TabPanel value="analytics">
          {completed ? <AnalyticsTab videoId={videoId} jobId={jobId} /> : null}
        </TabPanel>
        <TabPanel value="annotated">
          {completed ? <AnnotatedTab video={data} /> : null}
        </TabPanel>
        <TabPanel value="clips">
          {completed ? <ClipsTab videoId={videoId} jobId={jobId} large={expanded} /> : null}
        </TabPanel>
      </TabBar>

      <Confirm
        open={confirmAnnotate}
        onOpenChange={setConfirmAnnotate}
        title="Replace the annotated video?"
        description="The existing annotated copy is deleted and rebuilt from the current review decisions. The stored detections do not change."
        confirmLabel="Regenerate"
        onConfirm={() => {
          setConfirmAnnotate(false);
          annotate.mutate();
        }}
      />
      <ProcessingDialog
        key={videoId}
        open={chooseModel}
        onOpenChange={setChooseModel}
        onProcess={(modelId) => process.mutate(modelId)}
        title={processLabel(data.processing_status)}
        replacesTracks={completed}
      />
    </div>
  );
}

function processLabel(status: string): string {
  if (status === 'queued') return 'Queued';
  if (status === 'processing') return 'Processing…';
  if (status === 'failed') return 'Retry processing';
  if (status === 'completed') return 'Process again';
  return 'Start processing';
}

function text(error: unknown): string {
  return error instanceof Error ? error.message : 'Request failed';
}
