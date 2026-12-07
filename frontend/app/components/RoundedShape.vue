<script setup lang="ts">
defineProps<{ variant: 'tall' | 'square' | 'double' }>()
</script>

<template>
  <div class="shape" :class="variant" :aria-hidden="$slots.default ? undefined : 'true'">
    <slot />
  </div>
</template>

<style scoped>
.shape {
  background: var(--shape);
  border-radius: var(--radius);
  position: relative;
  overflow: hidden;
}
@supports (corner-shape: squircle) {
  .shape { corner-shape: squircle; }
}
.square { width: var(--sq-w); height: var(--sq-h); }
.tall { width: var(--tall-w); align-self: stretch; }
/* two squares tall, filling the slot the two empty placeholders used */
.double { width: var(--sq-w); height: calc(2 * var(--sq-h) + var(--gap)); }
</style>
