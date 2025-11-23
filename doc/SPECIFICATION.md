# CHFS (Consistent Hashing File System) 仕様書

## 概要

CHFS (Parallel Consistent Hashing File System) は、高性能コンピューティング (HPC) 環境向けに設計された分散並列ファイルシステムです。

**バージョン**: 3.1.0
**言語**: C
**ビルドシステム**: GNU Autotools (Autoconf/Automake)

### 主な特徴

- Consistent Hashing によるデータ分散
- pmemkv による永続メモリ (Persistent Memory) 対応
- RDMA (Remote Direct Memory Access) によるデータ転送
- バックエンド並列ファイルシステムの透過的キャッシング
- POSIX ファイル操作と MPI-IO のサポート
- I/O アウェアなフラッシングメカニズム

---

## ディレクトリ構成

```
chfs/
├── lib/          # コア CHFS クライアントライブラリ
├── chfsd/        # CHFS サーバー/デーモン
├── client/       # クライアントユーティリティ
│   └── mpi/      # MPI 関連ツール
├── dev/          # 開発・テスト環境
├── doc/          # ドキュメント
├── m4/           # Autoconf マクロ
└── pkgconfig/    # pkg-config ファイル
```

---

# 1. ライブラリ (lib/)

## 1.1 chfs.c / chfs.h - メインクライアント API

CHFS クライアントライブラリの主要実装。POSIX 互換のファイル操作 API を提供する。

### グローバル変数

| 変数名 | 型 | デフォルト値 | 説明 |
|--------|-----|-------------|------|
| `chfs_chunk_size` | int | 65536 | チャンクサイズ (バイト) |
| `chfs_rdma_thresh` | size_t | 32768 | RDMA 使用閾値 (バイト) |
| `chfs_rpc_timeout_msec` | int | 30000 | RPC タイムアウト (ミリ秒) |
| `chfs_node_list_cache_timeout` | int | 120 | ノードリストキャッシュタイムアウト (秒) |
| `chfs_async_access` | int | 0 | 非同期アクセスモード (0: 無効, 1: 有効) |
| `chfs_buf_size` | int | -1 | バッファサイズ (-1: chunk_size と同じ) |

### 構造体

#### `struct fd_table`
ファイルディスクリプタテーブルエントリ

| フィールド | 型 | 説明 |
|-----------|-----|------|
| `path` | char* | ファイルパス |
| `mode` | mode_t | ファイルモード |
| `cache_flags` | int | キャッシュフラグ |
| `chunk_size` | int | チャンクサイズ |
| `pos` | off_t | 現在位置 |
| `buf` | char* | バッファ |
| `buf_size` | int | バッファサイズ |
| `buf_off` | off_t | バッファオフセット |
| `buf_pos` | off_t | バッファ内位置 |
| `buf_dirty` | int | ダーティフラグ |
| `mutex` | ABT_mutex | ミューテックス |

### 公開関数

#### 初期化・終了

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_init` | `int chfs_init(const char *server)` | CHFS クライアントを初期化。環境変数 `CHFS_SERVER` またはパラメータからサーバーに接続。 |
| `chfs_init_margo` | `int chfs_init_margo()` | Margo インスタンスのみを初期化 (ring_list_init なし) |
| `chfs_initialized` | `int chfs_initialized()` | 初期化済みかどうかを返す |
| `chfs_term` | `int chfs_term()` | CHFS クライアントを終了 (sync 付き) |
| `chfs_term_without_sync` | `int chfs_term_without_sync()` | CHFS クライアントを終了 (sync なし) |
| `chfs_size` | `int chfs_size(void)` | リング内のノード数を返す |
| `chfs_version` | `const char *chfs_version(void)` | CHFS バージョン文字列を返す |

#### 設定

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_set_chunk_size` | `void chfs_set_chunk_size(int chunk_size)` | チャンクサイズを設定 |
| `chfs_set_buf_size` | `void chfs_set_buf_size(int buf_size)` | バッファサイズを設定 |
| `chfs_set_async_access` | `void chfs_set_async_access(int enable)` | 非同期アクセスモードを設定 |
| `chfs_set_rdma_thresh` | `void chfs_set_rdma_thresh(size_t thresh)` | RDMA 閾値を設定 |
| `chfs_set_rpc_timeout_msec` | `void chfs_set_rpc_timeout_msec(int timeout)` | RPC タイムアウトを設定 |
| `chfs_set_node_list_cache_timeout` | `void chfs_set_node_list_cache_timeout(int timeout)` | ノードリストキャッシュタイムアウトを設定 |
| `chfs_set_stagein_buf_size` | `void chfs_set_stagein_buf_size(int buf_size)` | ステージインバッファサイズを設定 |

#### ファイル操作

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_create` | `int chfs_create(const char *path, int32_t flags, mode_t mode)` | ファイルを作成 |
| `chfs_create_chunk_size` | `int chfs_create_chunk_size(const char *path, int32_t flags, mode_t mode, int chunk_size)` | 指定チャンクサイズでファイルを作成 |
| `chfs_open` | `int chfs_open(const char *path, int32_t flags)` | ファイルをオープン |
| `chfs_close` | `int chfs_close(int fd)` | ファイルをクローズ |
| `chfs_fsync` | `int chfs_fsync(int fd)` | バッファをフラッシュ |

#### 読み書き

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_pwrite` | `ssize_t chfs_pwrite(int fd, const void *buf, size_t size, off_t offset)` | 指定位置に書き込み |
| `chfs_write` | `ssize_t chfs_write(int fd, const void *buf, size_t size)` | 現在位置に書き込み |
| `chfs_pread` | `ssize_t chfs_pread(int fd, void *buf, size_t size, off_t offset)` | 指定位置から読み込み |
| `chfs_read` | `ssize_t chfs_read(int fd, void *buf, size_t size)` | 現在位置から読み込み |
| `chfs_seek` | `off_t chfs_seek(int fd, off_t off, int whence)` | ファイル位置を変更 |

#### ファイル属性・操作

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_truncate` | `int chfs_truncate(const char *path, off_t len)` | ファイルサイズを変更 |
| `chfs_ftruncate` | `int chfs_ftruncate(int fd, off_t len)` | fd 経由でファイルサイズを変更 |
| `chfs_unlink` | `int chfs_unlink(const char *path)` | ファイルを削除 |
| `chfs_stat` | `int chfs_stat(const char *path, struct stat *st)` | ファイル情報を取得 |
| `chfs_lstat` | `int chfs_lstat(const char *path, struct stat *st)` | シンボリックリンク情報を取得 |
| `chfs_fstat` | `int chfs_fstat(int fd, struct stat *st)` | fd 経由でファイル情報を取得 |
| `chfs_access` | `int chfs_access(const char *path, int mode)` | アクセス権を確認 |

#### ディレクトリ操作

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_mkdir` | `int chfs_mkdir(const char *path, mode_t mode)` | ディレクトリを作成 |
| `chfs_rmdir` | `int chfs_rmdir(const char *path)` | ディレクトリを削除 |
| `chfs_readdir` | `int chfs_readdir(const char *path, void *buf, filler_func)` | ディレクトリを読み込み |
| `chfs_readdir_index` | `int chfs_readdir_index(const char *path, int index, void *buf, filler_func)` | 特定インデックスのディレクトリを読み込み |
| `chfs_chdir` | `int chfs_chdir(const char *path)` | カレントディレクトリを変更 |
| `chfs_fchdir` | `int chfs_fchdir(int fd)` | fd 経由でカレントディレクトリを変更 |
| `chfs_path_at` | `char *chfs_path_at(int fd, const char *path)` | fd に対する相対パスを解決 |

#### シンボリックリンク

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_symlink` | `int chfs_symlink(const char *target, const char *path)` | シンボリックリンクを作成 |
| `chfs_readlink` | `int chfs_readlink(const char *path, char *buf, size_t size)` | シンボリックリンクを読み込み |

#### 同期・ステージイン

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_sync` | `void chfs_sync()` | 全ノードに同期リクエストを送信 |
| `chfs_stagein` | `int chfs_stagein(const char *path)` | バックエンドからファイルをステージイン |

#### Linux 固有

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `chfs_linux_getdents64` | `int chfs_linux_getdents64(int fd, char dirp[], size_t count)` | Linux getdents64 互換 API |

### 内部関数

| 関数 | 説明 |
|------|------|
| `fd_table_init` | ファイルディスクリプタテーブルを初期化 |
| `fd_table_term` | ファイルディスクリプタテーブルを終了 |
| `create_fd` | 新しいファイルディスクリプタを作成 |
| `clear_fd` | ファイルディスクリプタをクリア |
| `get_fd_table` | ファイルディスクリプタテーブルエントリを取得 |
| `fd_pos_set` | ファイル位置を設定 |
| `fd_pos_get` | ファイル位置を取得 |
| `fd_pos_fetch_and_add` | ファイル位置をアトミックに更新 |
| `fd_flush` | ファイルディスクリプタのバッファをフラッシュ |
| `fd_write` | バッファ経由で書き込み |
| `fd_read` | バッファ経由で読み込み |
| `chfs_pwrite_internal_sync` | 同期書き込み (内部) |
| `chfs_pwrite_internal_async` | 非同期書き込み (内部) |
| `chfs_pread_internal_sync` | 同期読み込み (内部) |
| `chfs_pread_internal_async` | 非同期読み込み (内部) |

### 定数

| 定数 | 値 | 説明 |
|------|-----|------|
| `CHFS_O_CACHE` | `(1 << 28)` | キャッシュフラグ |
| `CHFS_S_IFREP` | `(4 << 28)` | レプリカフラグ |
| `UNLINK_CHUNK_SIZE` | 10 | unlink 時の一括削除チャンク数 |

---

## 1.2 fs_client.c - ファイルシステム RPC クライアント

サーバーとの RPC 通信を行うクライアント側実装。

### 構造体

#### `struct env`
RPC 環境情報

| フィールド | 型 | 説明 |
|-----------|-----|------|
| `mid` | margo_instance_id | Margo インスタンス ID |
| `create_rpc` | hg_id_t | create RPC ID |
| `stat_rpc` | hg_id_t | stat RPC ID |
| `write_rpc` | hg_id_t | write RPC ID |
| `read_rpc` | hg_id_t | read RPC ID |
| `write_rdma_rpc` | hg_id_t | write_rdma RPC ID |
| `read_rdma_rpc` | hg_id_t | read_rdma RPC ID |
| `copy_rdma_rpc` | hg_id_t | copy_rdma RPC ID |
| `truncate_rpc` | hg_id_t | truncate RPC ID |
| `remove_rpc` | hg_id_t | remove RPC ID |
| `readdir_rpc` | hg_id_t | readdir RPC ID |
| `unlink_all_rpc` | hg_id_t | unlink_all RPC ID |
| `sync_rpc` | hg_id_t | sync RPC ID |

### 関数

#### 初期化・終了

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `fs_client_init` | `void fs_client_init(margo_instance_id mid, int timeout)` | RPC クライアントを初期化 |
| `fs_client_init_internal` | `void fs_client_init_internal(margo_instance_id mid, int timeout, ...)` | RPC ID を指定して初期化 |
| `fs_client_init_more_internal` | `void fs_client_init_more_internal(hg_id_t read_rdma_rpc, hg_id_t readdir_rpc)` | 追加 RPC ID を設定 |
| `fs_client_term` | `void fs_client_term()` | RPC クライアントを終了 |

#### 同期 RPC

| 関数 | 説明 |
|------|------|
| `fs_rpc_inode_create` | inode 作成 RPC |
| `fs_rpc_inode_stat` | inode 情報取得 RPC |
| `fs_rpc_inode_write` | inode 書き込み RPC |
| `fs_rpc_inode_read` | inode 読み込み RPC |
| `fs_rpc_inode_write_rdma` | inode RDMA 書き込み RPC |
| `fs_rpc_inode_read_rdma` | inode RDMA 読み込み RPC |
| `fs_rpc_inode_copy_rdma` | inode RDMA コピー RPC |
| `fs_rpc_inode_truncate` | inode truncate RPC |
| `fs_rpc_inode_remove` | inode 削除 RPC |
| `fs_rpc_readdir` | ディレクトリ読み込み RPC |
| `fs_rpc_readdir_replica` | レプリカ付きディレクトリ読み込み RPC |

#### 非同期 RPC

| 関数 | 説明 |
|------|------|
| `fs_async_rpc_inode_write` | 非同期 inode 書き込み RPC 開始 |
| `fs_async_rpc_inode_write_wait` | 非同期 inode 書き込み RPC 待機 |
| `fs_async_rpc_inode_read` | 非同期 inode 読み込み RPC 開始 |
| `fs_async_rpc_inode_read_wait` | 非同期 inode 読み込み RPC 待機 |
| `fs_async_rpc_inode_write_rdma` | 非同期 RDMA 書き込み RPC 開始 |
| `fs_async_rpc_inode_write_rdma_wait` | 非同期 RDMA 書き込み RPC 待機 |
| `fs_async_rpc_inode_read_rdma` | 非同期 RDMA 読み込み RPC 開始 |
| `fs_async_rpc_inode_read_rdma_wait` | 非同期 RDMA 読み込み RPC 待機 |
| `fs_async_rpc_inode_sync_request` | 非同期 sync RPC 開始 |
| `fs_async_rpc_inode_sync_wait` | 非同期 sync RPC 待機 |
| `fs_async_rpc_inode_unlink_chunk_all_request` | 非同期 unlink_all RPC 開始 |
| `fs_async_rpc_inode_unlink_chunk_all_wait` | 非同期 unlink_all RPC 待機 |

---

## 1.3 ring_list.c / ring_list.h - Consistent Hashing リング管理

Consistent Hashing リングの管理とノード検索を行う。

### 構造体

#### `struct ring_node`
リングノード情報

| フィールド | 型 | 説明 |
|-----------|-----|------|
| `address` | char* | サーバーアドレス |
| `name` | char* | ノード名 |
| `hash` | HASH_T | ハッシュ値 |

#### `struct ring_list`
リングリスト

| フィールド | 型 | 説明 |
|-----------|-----|------|
| `n` | int | ノード数 |
| `nodes` | struct ring_node* | ノード配列 |

### 関数

#### 初期化・終了

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `ring_list_init` | `void ring_list_init(char *self, char *name)` | リングリストを初期化 |
| `ring_list_term` | `void ring_list_term()` | リングリストを終了 |
| `ring_list_update` | `void ring_list_update(node_list_t *src)` | リングリストを更新 |

#### 検索

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `ring_list_lookup` | `char *ring_list_lookup(const char *key, int key_size)` | キーに対応するノードを検索 |
| `ring_list_lookup_index` | `char *ring_list_lookup_index(int i)` | インデックスでノードを検索 |
| `ring_list_is_in_charge` | `int ring_list_is_in_charge(const char *key, int key_size)` | 自ノードが担当かどうか判定 |

#### 管理

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `ring_list_size` | `int ring_list_size(void)` | ノード数を返す |
| `ring_list_remove` | `void ring_list_remove(char *host)` | ノードを削除 |
| `ring_list_copy` | `void ring_list_copy(node_list_t *list)` | リングリストをコピー |
| `ring_list_copy_free` | `void ring_list_copy_free(node_list_t *list)` | コピーしたリストを解放 |
| `ring_list_display` | `void ring_list_display(int n)` | リングリストを表示 |
| `ring_list_csv` | `void ring_list_csv(int n)` | リングリストを CSV 出力 |
| `ring_list_is_coordinator` | `int ring_list_is_coordinator(char *self)` | コーディネータかどうか判定 |

#### 設定

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `ring_list_set_client` | `void ring_list_set_client(char *client)` | クライアントアドレスを設定 |
| `ring_list_set_lookup_local` | `void ring_list_set_lookup_local(int enable)` | ローカル検索モードを設定 |
| `ring_list_does_lookup_local` | `int ring_list_does_lookup_local()` | ローカル検索モードかどうか |
| `ring_list_does_lookup_direct` | `int ring_list_does_lookup_direct()` | ダイレクト検索モードかどうか |
| `ring_list_set_lookup_relay_group` | `void ring_list_set_lookup_relay_group(int group)` | リレーグループを設定 |
| `ring_list_get_lookup_relay_group` | `int ring_list_get_lookup_relay_group()` | リレーグループを取得 |
| `ring_list_set_lookup_relay_group_auto` | `void ring_list_set_lookup_relay_group_auto(int enable)` | 自動リレーグループを設定 |
| `ring_list_does_lookup_relay_group_auto` | `int ring_list_does_lookup_relay_group_auto()` | 自動リレーグループかどうか |

### ハッシュアルゴリズム

コンパイル時オプションにより選択可能:
- `USE_DIGEST_MD5`: MD5 ハッシュ
- `USE_DIGEST_MURMUR3`: Murmur3 ハッシュ (デフォルト)
- デフォルト: Koyama ハッシュ

---

## 1.4 path.c / path.h - パス操作ユーティリティ

パス正規化とバックエンドパス変換を行う。

### グローバル変数

| 変数 | 型 | 説明 |
|------|-----|------|
| `cwd_path` | char* | 現在の作業ディレクトリ |
| `backend_path` | char* | バックエンドパス |
| `subdir_path` | char* | サブディレクトリパス |

### 関数

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `path_set_cwd` | `void path_set_cwd(char *path, const char *diag)` | CWD を設定 |
| `path_get_cwd` | `char *path_get_cwd()` | CWD を取得 |
| `canonical_path` | `char *canonical_path(const char *path)` | 相対パスを正規化 |
| `canonical_fullpath` | `char *canonical_fullpath(const char *path)` | フルパスを正規化 |
| `path_set_subdir_path` | `void path_set_subdir_path(const char *path)` | サブディレクトリパスを設定 |
| `path_set_backend_path` | `void path_set_backend_path(const char *path)` | バックエンドパスを設定 |
| `path_backend` | `char *path_backend(const char *path)` | CHFS パスからバックエンドパスを生成 |
| `path_backend_root` | `char *path_backend_root()` | バックエンドルートパスを取得 |

---

## 1.5 backend.c / backend.h - バックエンドファイルシステムアクセス

バックエンド (ホスト) ファイルシステムへのアクセスを提供。

### 関数

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `backend_write` | `int backend_write(char *dst, int flags, mode_t mode, const char *buf, size_t size, off_t off)` | バックエンドに書き込み |
| `backend_write_key` | `int backend_write_key(const char *key, mode_t mode, const char *buf, size_t size, off_t off)` | キーからバックエンドに書き込み |
| `backend_stat` | `int backend_stat(char *path, size_t psize, size_t chunk_size, uint32_t flag, struct fs_stat *st)` | バックエンドの stat を取得 |
| `backend_read` | `char *backend_read(char *path, size_t psize, size_t chunk_size, struct fs_stat *st, size_t *size)` | バックエンドから読み込み |

---

## 1.6 log.c / log.h - ロギング

ログ出力機能を提供。

### ログレベル

| レベル | 値 | 説明 |
|--------|-----|------|
| `LOG_EMERG` | 0 | システム使用不可 |
| `LOG_ALERT` | 1 | 即時対応必要 |
| `LOG_CRIT` | 2 | クリティカル |
| `LOG_ERR` | 3 | エラー |
| `LOG_WARNING` | 4 | 警告 |
| `LOG_NOTICE` | 5 | 注意 (デフォルト) |
| `LOG_INFO` | 6 | 情報 |
| `LOG_DEBUG` | 7 | デバッグ |

### 関数

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `log_priority_from_name` | `int log_priority_from_name(char *name)` | 名前から優先度を取得 |
| `log_name_from_priority` | `char *log_name_from_priority(int priority)` | 優先度から名前を取得 |
| `log_set_priority_max_level` | `void log_set_priority_max_level(int priority)` | 最大ログレベルを設定 |
| `log_message` | `void log_message(int priority, const char *format, ...)` | メッセージをログ出力 |
| `log_error` | `void log_error(const char *format, ...)` | エラーメッセージを出力 |
| `log_warning` | `void log_warning(const char *format, ...)` | 警告メッセージを出力 |
| `log_notice` | `void log_notice(const char *format, ...)` | 注意メッセージを出力 |
| `log_info` | `void log_info(const char *format, ...)` | 情報メッセージを出力 |
| `log_debug` | `void log_debug(const char *format, ...)` | デバッグメッセージを出力 |
| `log_fatal` | `void log_fatal(const char *format, ...)` | 致命的エラー (exit) |
| `log_syslog_open` | `void log_syslog_open(const char *log_identifier, int option, int facility)` | syslog を開く |
| `log_file_open` | `int log_file_open(const char *path)` | ログファイルを開く |
| `log_term` | `void log_term()` | ロギングを終了 |

---

## 1.7 その他のライブラリファイル

### ハッシュ関数

| ファイル | 説明 |
|---------|------|
| `md5.c` / `md5.h` | MD5 ハッシュ実装 |
| `murmur3.c` / `murmur3.h` | Murmur3 ハッシュ実装 |
| `koyama_hash.c` / `koyama_hash.h` | Koyama ハッシュ実装 |
| `shash.c` | 簡易ハッシュ実装 |

### エラー処理

| ファイル | 説明 |
|---------|------|
| `chfs_err.c` / `chfs_err.h` | CHFS エラー処理 |
| `fs_err.c` / `fs_err.h` | ファイルシステムエラー処理 |
| `kv_err.c` / `kv_err.h` | KV ストアエラー処理 |

### 型定義

| ファイル | 説明 |
|---------|------|
| `fs_types.h` | ファイルシステム型定義 |
| `kv_types.h` | KV ストア型定義 |
| `ring_types.h` | リング型定義 |

### ユーティリティ

| ファイル | 説明 |
|---------|------|
| `timespec.c` / `timespec.h` | 時間操作ユーティリティ |
| `key.c` / `key.h` | キー操作ユーティリティ |
| `file.c` / `file.h` | ファイル操作ユーティリティ |

---

# 2. サーバー/デーモン (chfsd/)

## 2.1 chfsd.c - メインデーモン

CHFS サーバーデーモンの実装。

### コマンドラインオプション

| オプション | 引数 | 説明 |
|-----------|------|------|
| `-b` | backend_dir | バックエンドディレクトリ |
| `-B` | subdir | サブディレクトリ |
| `-c` | db_dir | データベースディレクトリ (デフォルト: /tmp) |
| `-d` | - | デバッグモード (フォアグラウンド + デバッグログ) |
| `-f` | - | フォアグラウンドモード |
| `-F` | num | フラッシュスレッド数 |
| `-h` | host[:port]/device | ホストアドレス |
| `-H` | interval | ハートビート間隔 (秒) |
| `-I` | niothreads | I/O スレッド数 |
| `-l` | log_file | ログファイル |
| `-L` | log_priority | ログ優先度 |
| `-n` | vname | 仮想名 (ハッシュ用) |
| `-N` | virtual_name | 仮想名 |
| `-p` | protocol | プロトコル (デフォルト: sockets) |
| `-P` | pid_file | PID ファイル |
| `-s` | db_size | データベースサイズ |
| `-S` | server_info_file | サーバー情報ファイル |
| `-t` | timeout | RPC タイムアウト (ミリ秒) |
| `-T` | nthreads | スレッド数 |
| `-U` | flush_interval | フラッシュ間隔 |
| `-Z` | - | プロファイル有効化 |

### 関数

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `ring_fatal` | `void ring_fatal(hg_return_t err, const char *diag)` | リングエラー時に致命的エラー |
| `join_ring` | `void join_ring(margo_instance_id mid, const char *server)` | リングに参加 |
| `leave` | `static void leave()` | リングから離脱 |
| `handle_sig` | `void *handle_sig(void *arg)` | シグナルハンドラ |
| `check_directory` | `static void check_directory(char *dir)` | ディレクトリ存在確認 |
| `write_pid` | `static void write_pid(char *file)` | PID ファイル書き込み |
| `usage` | `void usage(char *prog_name)` | 使用方法を表示 |
| `main` | `int main(int argc, char *argv[])` | メイン関数 |

---

## 2.2 fs_server.c - ファイルシステム RPC サーバー

ファイルシステム RPC ハンドラの実装。

### RPC ハンドラ

| RPC 名 | ハンドラ関数 | 説明 |
|--------|-------------|------|
| `inode_create` | `inode_create(hg_handle_t h)` | inode 作成 |
| `inode_stat` | `inode_stat(hg_handle_t h)` | inode 情報取得 |
| `inode_write` | `inode_write(hg_handle_t h)` | inode 書き込み |
| `inode_write_rdma` | `inode_write_rdma(hg_handle_t h)` | inode RDMA 書き込み |
| `inode_read` | `inode_read(hg_handle_t h)` | inode 読み込み |
| `inode_read_rdma` | `inode_read_rdma(hg_handle_t h)` | inode RDMA 読み込み |
| `inode_copy_rdma` | `inode_copy_rdma(hg_handle_t h)` | inode RDMA コピー |
| `inode_truncate` | `inode_truncate(hg_handle_t h)` | inode truncate |
| `inode_remove` | `inode_remove(hg_handle_t h)` | inode 削除 |
| `inode_unlink_chunk_all` | `inode_unlink_chunk_all(hg_handle_t h)` | 全チャンク削除 |
| `inode_sync` | `inode_sync(hg_handle_t h)` | 同期 |

### 管理関数

| 関数 | シグネチャ | 説明 |
|------|-----------|------|
| `fs_server_init` | `void fs_server_init(margo_instance_id mid, char *db_dir, size_t db_size, int timeout, int niothreads)` | サーバー初期化 |
| `fs_server_term` | `void fs_server_term()` | サーバー終了 |

---

## 2.3 その他のサーバーファイル

| ファイル | 説明 |
|---------|------|
| `ring_rpc.c` | リング RPC ハンドラ |
| `fs_hook.c` | ファイルシステムフック |
| `fs_server_kv.c` | KV ストアバックエンド |
| `fs_server_posix.c` | POSIX バックエンド |
| `fs_kv.c` | KV ファイルシステム操作 |
| `fs_posix.c` | POSIX ファイルシステム操作 |
| `pmemkv.c` | pmemkv 統合 |
| `backend_local.c` | ローカルバックエンド |
| `flush.c` | フラッシュロジック |
| `lock.c` | 並行制御 |
| `profile.c` | パフォーマンスプロファイル |
| `ring.c` | リング管理 |
| `host.c` | ホスト管理 |

---

# 3. クライアントツール (client/)

## 3.1 chfuse.c - FUSE マウントツール

FUSE (Filesystem in Userspace) を使用して CHFS をマウントするツール。

### FUSE オペレーション

| オペレーション | 関数 | 説明 |
|---------------|------|------|
| `init` | `chfuse_init` | 初期化 |
| `destroy` | `chfuse_destroy` | 終了 |
| `getattr` | `chfuse_getattr` | 属性取得 |
| `create` | `chfuse_create` | ファイル作成 |
| `open` | `chfuse_open` | ファイルオープン |
| `release` | `chfuse_release` | ファイルクローズ |
| `truncate` | `chfuse_truncate` | サイズ変更 |
| `write` | `chfuse_write` | 書き込み |
| `read` | `chfuse_read` | 読み込み |
| `fsync` | `chfuse_fsync` | 同期 |
| `unlink` | `chfuse_unlink` | ファイル削除 |
| `mkdir` | `chfuse_mkdir` | ディレクトリ作成 |
| `rmdir` | `chfuse_rmdir` | ディレクトリ削除 |
| `readdir` | `chfuse_readdir` | ディレクトリ読み込み |
| `utimens` | `chfuse_utimens` | タイムスタンプ更新 (未実装) |
| `symlink` | `chfuse_symlink` | シンボリックリンク作成 |
| `readlink` | `chfuse_readlink` | シンボリックリンク読み込み |

### コマンドラインオプション

| オプション | 説明 |
|-----------|------|
| `--server=<s>` | サーバー名 |
| `-h`, `--help` | ヘルプ表示 |
| `-V`, `--version` | バージョン表示 |

---

## 3.2 その他のクライアントツール

| ファイル | ツール名 | 説明 |
|---------|---------|------|
| `chlist.c` | chlist | サーバーリスト表示 |
| `chmkdir.c` | chmkdir | ディレクトリ作成 |
| `chrmdir.c` | chrmdir | ディレクトリ削除 |
| `koyamasum.c` | koyamasum | Koyama ハッシュチェックサム |
| `murmur3sum.c` | murmur3sum | Murmur3 ハッシュチェックサム |
| `chfsctl.in` | chfsctl | 管理スクリプト |

### MPI ツール (client/mpi/)

| ファイル | ツール名 | 説明 |
|---------|---------|------|
| `chfind.c` | chfind | MPI 並列ファイル検索 |
| `chstagein.c` | chstagein | 並列ステージインツール |

---

# 4. 環境変数

| 環境変数 | 説明 | デフォルト |
|---------|------|-----------|
| `CHFS_SERVER` | サーバーアドレス (カンマ区切り) | - |
| `CHFS_CHUNK_SIZE` | チャンクサイズ (バイト) | 65536 |
| `CHFS_BUF_SIZE` | バッファサイズ (バイト) | chunk_size |
| `CHFS_ASYNC_ACCESS` | 非同期アクセスモード | 0 |
| `CHFS_RDMA_THRESH` | RDMA 閾値 (バイト) | 32768 |
| `CHFS_RPC_TIMEOUT_MSEC` | RPC タイムアウト (ミリ秒) | 30000 |
| `CHFS_NODE_LIST_CACHE_TIMEOUT` | ノードリストキャッシュタイムアウト (秒) | 120 |
| `CHFS_LOG_PRIORITY` | ログ優先度 | notice |
| `CHFS_SUBDIR_PATH` | サブディレクトリパス | - |
| `CHFS_BACKEND_PATH` | バックエンドパス | - |
| `CHFS_LOOKUP_LOCAL` | ローカル検索モード | 0 |
| `CHFS_LOOKUP_RELAY_GROUP` | リレーグループサイズ | 0 |
| `CHFS_LOOKUP_RELAY_GROUP_AUTO` | 自動リレーグループ | 0 |

---

# 5. エラーコード

## KV エラー (kv_err.h)

| コード | 名前 | 説明 |
|--------|------|------|
| 0 | `KV_SUCCESS` | 成功 |
| -1 | `KV_ERR_NO_ENTRY` | エントリなし |
| -2 | `KV_ERR_NO_SPACE` | 空き容量なし |
| -3 | `KV_ERR_NO_MEMORY` | メモリ不足 |
| -4 | `KV_ERR_LOOKUP` | ルックアップエラー |
| -5 | `KV_ERR_BULK_CREATE` | Bulk 作成エラー |
| -6 | `KV_ERR_BULK_TRANSFER` | Bulk 転送エラー |
| -7 | `KV_ERR_SERVER_DOWN` | サーバーダウン |
| -8 | `KV_ERR_NO_BACKEND_PATH` | バックエンドパスなし |
| -9 | `KV_ERR_PARTIAL_WRITE` | 部分書き込み |

---

# 6. 依存ライブラリ

| ライブラリ | 説明 | 必須/オプション |
|-----------|------|----------------|
| Margo | HPC 向け RPC フレームワーク | 必須 |
| Mercury | RPC 基盤 | 必須 |
| Argobots | 軽量スレッドライブラリ | 必須 |
| FUSE | ユーザー空間ファイルシステム | オプション |
| pmemkv | 永続メモリ KV ストア | オプション |
| libpmem | 永続メモリサポート | オプション |
| abt-io | 非同期 I/O フレームワーク | オプション |
| MPI | 並列処理 | オプション |

---

# 7. ビルドオプション

configure.ac で定義されるオプション:

| オプション | 説明 |
|-----------|------|
| `--enable-modular-hashing` | モジュラーハッシングを有効化 |
| `--enable-xattr` | 拡張属性を有効化 |
| `--enable-hash-port` | ハッシュポートを有効化 |
| `--enable-zero-copy-read-rdma` | ゼロコピー RDMA 読み込みを有効化 |
| `--with-pmemkv` | pmemkv サポートを有効化 |
| `--with-abt-io` | abt-io サポートを有効化 |
| `USE_DIGEST_MD5` | MD5 ダイジェストを使用 |
| `USE_DIGEST_MURMUR3` | Murmur3 ダイジェストを使用 |

---

*このドキュメントは CHFS バージョン 3.1.0 に基づいて作成されています。*
