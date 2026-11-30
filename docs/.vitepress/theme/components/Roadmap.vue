<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

// 读取当前页面 frontmatter 里的 stages 列表
const { frontmatter } = useData()
// 每个阶段的数据结构
interface Stage {
  title: string
  desc: string
  status?: 'done' | 'doing' | 'todo'
  tags?: string[]
  links: { text: string; link: string }[]
}

const stages = computed<Stage[]>(() => frontmatter.value.stages || [])

// 状态 → 显示文字
const statusText: Record<string, string> = {
  done: 'Done',
  doing: 'In progress',
  todo: 'Planned'
}
</script>

<template>
  <div class="roadmap-grid">
    <div v-for="(stage, i) in stages" :key="stage.title" class="roadmap-card">
      <div class="card-head">
        <span class="card-num">{{ String(i + 1).padStart(2, '0') }}</span>
        <span v-if="stage.status" class="card-status" :class="stage.status">
          {{ statusText[stage.status] || stage.status }}
        </span>
      </div>

      <h3 class="card-title">{{ stage.title }}</h3>
      <p class="card-desc">{{ stage.desc }}</p>

      <div v-if="stage.tags" class="card-tags">
        <span v-for="tag in stage.tags" :key="tag" class="card-tag">{{ tag }}</span>
      </div>

      <div class="card-links">
        <a v-for="l in stage.links" :key="l.link" class="card-link" :href="withBase(l.link)">
          {{ l.text }} →
        </a>
      </div>
    </div>
  </div>
</template>

<style scoped>
.roadmap-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 20px;
  margin-top: 32px;
}
.roadmap-card {
  display: flex;
  flex-direction: column;
  padding: 20px 22px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
  transition: border-color 0.2s, transform 0.2s;
}
.roadmap-card:hover {
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}
.card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.card-num {
  font-size: 28px;
  font-weight: 700;
  color: var(--vp-c-brand-1);
  line-height: 1;
}
.card-status {
  font-size: 12px;
  padding: 2px 10px;
  border-radius: 999px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.card-status.done  { background: var(--vp-c-green-soft);  color: var(--vp-c-green-1); }
.card-status.doing { background: var(--vp-c-yellow-soft); color: var(--vp-c-yellow-1); }
.vp-doc .card-title {
  margin: 14px 0 8px;
  padding: 0;
  border: none;
  font-size: 18px;
}
.vp-doc .card-desc {
  margin: 0;
  flex: 1;
  font-size: 14px;
  line-height: 1.7;
  color: var(--vp-c-text-2);
}
.card-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 12px;
}
.card-tag {
  font-size: 12px;
  padding: 1px 8px;
  border-radius: 6px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}
.card-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-top: 16px;
}
.vp-doc .card-link {
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
}
</style>