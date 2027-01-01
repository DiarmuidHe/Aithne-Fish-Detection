import type { Video } from '@/api/types';
import { annotatedVideoUrl, isAnnotating } from '@/api/videos';
import { AnchorButton } from '@/components/base/button';
import { EmptyState } from '@/components/base/feedback';
import { DownloadIcon } from '@/icons';
import { formatDateTime } from '@/lib/format';

import styles from './detail.module.css';

export function AnnotatedTab({ video }: { video: Video }) {
  if (isAnnotating(video)) {
    return (
      <EmptyState
        title="Drawing the annotated video"
        body="This can take several minutes for a long video. You can leave this page; the video appears here when it is ready."
      />
    );
  }

  // After a failed attempt the previous copy, if there is one, is still worth showing.
  if (video.annotation_state === 'failed' && !video.annotated_at) {
    return (
      <EmptyState
        title="The annotated video could not be made"
        body={video.annotation_error ?? 'Select "Generate annotated video" above to try again.'}
      />
    );
  }

  if (!video.annotated_at) {
    return (
      <EmptyState
        title="No annotated copy yet"
        body='Select "Generate annotated video" above to draw boxes on the frames that contain accepted detections. Generating does not change any stored result.'
      />
    );
  }

  return (
    <div className={styles.mediaPanel}>
      <video
        className={styles.player}
        controls
        preload="metadata"
        src={annotatedVideoUrl(video.id, video.annotated_at)}
      />
      <div className={styles.actions}>
        <AnchorButton
          size="small"
          href={annotatedVideoUrl(video.id, video.annotated_at, true)}
          download
        >
          <DownloadIcon />
          Download MP4
        </AnchorButton>
        <span className="note">Generated {formatDateTime(video.annotated_at)}</span>
      </div>
      {video.annotation_state === 'failed' ? (
        <p className={styles.mediaNote}>
          This is the previous copy. The last attempt failed: {video.annotation_error}
        </p>
      ) : null}
      <p className={styles.mediaNote}>
        Boxes are drawn only on frames containing accepted database detections. A later review
        decision clears this copy, so regenerate it after reviewing.
      </p>
    </div>
  );
}
