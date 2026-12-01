<script setup lang="ts">
useHead({ title: 'CubeVision' })
const { connect } = useConversation()
onMounted(connect)
</script>

<template>
  <div class="page">
    <AppHeader>
      <template #actions>
        <MicButton />
      </template>
    </AppHeader>
    <ShapeLayout />
  </div>
</template>

<style scoped>
.page {
  height: 100vh;
  height: 100dvh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
</style>
